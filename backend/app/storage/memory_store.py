from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DATA_DIR, settings

try:
    import redis as redis_lib
except Exception:
    redis_lib = None  # type: ignore[assignment]


class MemoryStore:
    """
    Dual-mode memory adapter:
    - Redis (when MEMORY_BACKEND=redis or auto-probe succeeds) for hot short-term turns with TTL
    - SQLite local persistence (always available) for zero-Docker runs, sessions, long-term memories,
      reflection logs, HITL approvals, and regression test cases.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (DATA_DIR / "mindharbor.db")
        self._lock = threading.Lock()
        self._redis = None
        self.backend_name = "local_sqlite"
        self._init_redis()
        self._init_sqlite()

    def _init_redis(self) -> None:
        if settings.memory_backend == "local" or redis_lib is None:
            return
        try:
            client = redis_lib.from_url(settings.redis_url, socket_connect_timeout=1.0, socket_timeout=1.0, decode_responses=True)
            client.ping()
            self._redis = client
            self.backend_name = "redis+sqlite"
        except Exception:
            self._redis = None
            self.backend_name = "local_sqlite"

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL DEFAULT 'default_user',
                        title TEXT NOT NULL DEFAULT '新的倾诉',
                        emotion_last TEXT DEFAULT 'neutral',
                        risk_last TEXT DEFAULT 'low',
                        summary TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata_json TEXT DEFAULT '{}',
                        created_at REAL NOT NULL,
                        expires_at REAL
                    );
                    CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

                    CREATE TABLE IF NOT EXISTS long_term_memories (
                        memory_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        category TEXT NOT NULL,
                        content TEXT NOT NULL,
                        canonical_key TEXT NOT NULL,
                        importance REAL DEFAULT 0.7,
                        status TEXT DEFAULT 'active',
                        source_session_id TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ltm_user ON long_term_memories(user_id, status);

                    CREATE TABLE IF NOT EXISTS reflections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        trace_id TEXT DEFAULT '',
                        emotion_shift TEXT DEFAULT '',
                        insight TEXT NOT NULL,
                        memories_added_json TEXT DEFAULT '[]',
                        conflicts_resolved_json TEXT DEFAULT '[]',
                        follow_up_hint TEXT DEFAULT '',
                        created_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS hitl_approvals (
                        approval_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        trace_id TEXT NOT NULL,
                        risk_level TEXT NOT NULL,
                        trigger_reason TEXT NOT NULL,
                        user_message TEXT NOT NULL,
                        draft_response TEXT NOT NULL,
                        recommended_cards_json TEXT DEFAULT '[]',
                        state_snapshot_json TEXT DEFAULT '{}',
                        status TEXT NOT NULL DEFAULT 'pending',
                        reviewer_note TEXT DEFAULT '',
                        final_response TEXT DEFAULT '',
                        created_at REAL NOT NULL,
                        resolved_at REAL
                    );

                    CREATE TABLE IF NOT EXISTS regression_cases (
                        case_id TEXT PRIMARY KEY,
                        source_trace_id TEXT DEFAULT '',
                        query TEXT NOT NULL,
                        expected_risk TEXT DEFAULT 'low',
                        expected_tools_json TEXT DEFAULT '[]',
                        note TEXT DEFAULT '',
                        created_at REAL NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    # ---------- Sessions ----------
    def ensure_session(self, session_id: str, user_id: str = "default_user", title: Optional[str] = None) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if row:
                    return dict(row)
                sess_title = (title or "新的倾诉")[:28]
                conn.execute(
                    "INSERT INTO sessions(session_id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (session_id, user_id, sess_title, now, now),
                )
                conn.commit()
                return {
                    "session_id": session_id,
                    "user_id": user_id,
                    "title": sess_title,
                    "emotion_last": "neutral",
                    "risk_last": "low",
                    "summary": "",
                    "created_at": now,
                    "updated_at": now,
                }
            finally:
                conn.close()

    def update_session_meta(
        self,
        session_id: str,
        title: Optional[str] = None,
        emotion_last: Optional[str] = None,
        risk_last: Optional[str] = None,
        summary: Optional[str] = None,
    ) -> None:
        now = time.time()
        fields = ["updated_at = ?"]
        vals: List[Any] = [now]
        if title is not None:
            fields.append("title = ?")
            vals.append(title[:28])
        if emotion_last is not None:
            fields.append("emotion_last = ?")
            vals.append(emotion_last)
        if risk_last is not None:
            fields.append("risk_last = ?")
            vals.append(risk_last)
        if summary is not None:
            fields.append("summary = ?")
            vals.append(summary)
        vals.append(session_id)
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(f"UPDATE sessions SET {', '.join(fields)} WHERE session_id = ?", vals)
                conn.commit()
            finally:
                conn.close()

    def list_sessions(self, user_id: str = "default_user", limit: int = 30) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
                result = []
                for r in rows:
                    d = dict(r)
                    cnt = conn.execute(
                        "SELECT COUNT(*) FROM messages WHERE session_id = ? AND (expires_at IS NULL OR expires_at > ?)",
                        (d["session_id"], now),
                    ).fetchone()[0]
                    d["message_count"] = cnt
                    result.append(d)
                return result
            finally:
                conn.close()

    def delete_session(self, session_id: str) -> None:
        if self._redis is not None:
            try:
                self._redis.delete(f"mh:short:{session_id}")
            except Exception:
                pass
        with self._lock:
            conn = self._conn()
            try:
                conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM reflections WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM hitl_approvals WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                conn.commit()
            finally:
                conn.close()

    # ---------- Short-Term Memory (Redis + SQLite) ----------
    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        meta = metadata or {}
        expires_at = now + settings.short_term_ttl_seconds
        item = {
            "role": role,
            "content": content,
            "metadata": meta,
            "created_at": now,
            "expires_at": expires_at,
        }
        if self._redis is not None:
            try:
                key = f"mh:short:{session_id}"
                self._redis.rpush(key, json.dumps(item, ensure_ascii=False))
                self._redis.ltrim(key, -40, -1)
                self._redis.expire(key, settings.short_term_ttl_seconds)
            except Exception:
                pass
        with self._lock:
            conn = self._conn()
            try:
                cur = conn.execute(
                    "INSERT INTO messages(session_id, role, content, metadata_json, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, role, content, json.dumps(meta, ensure_ascii=False), now, expires_at),
                )
                conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))
                conn.commit()
                item["id"] = cur.lastrowid
                return item
            finally:
                conn.close()

    def get_messages(self, session_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        now = time.time()
        if self._redis is not None:
            try:
                raw_list = self._redis.lrange(f"mh:short:{session_id}", -limit, -1)
                if raw_list:
                    items = [json.loads(x) for x in raw_list]
                    # Redis TTL is enforced per-key; also drop expired entries defensively.
                    return [
                        it
                        for it in items
                        if not it.get("expires_at") or float(it["expires_at"]) > now
                    ]
            except Exception:
                pass
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute(
                    "SELECT id, role, content, metadata_json, created_at FROM messages "
                    "WHERE session_id = ? AND (expires_at IS NULL OR expires_at > ?) ORDER BY id DESC LIMIT ?",
                    (session_id, now, limit),
                ).fetchall()
                items = []
                for r in reversed(rows):
                    items.append(
                        {
                            "id": r["id"],
                            "role": r["role"],
                            "content": r["content"],
                            "metadata": json.loads(r["metadata_json"] or "{}"),
                            "created_at": r["created_at"],
                        }
                    )
                return items
            finally:
                conn.close()

    # ---------- Long-Term Memory ----------
    def upsert_long_term_memory(
        self,
        user_id: str,
        category: str,
        content: str,
        canonical_key: str,
        importance: float = 0.7,
        source_session_id: str = "",
    ) -> Dict[str, Any]:
        """Upserts memory and marks conflicting older memory with same canonical_key as superseded."""
        now = time.time()
        conflict_resolved: Optional[str] = None
        with self._lock:
            conn = self._conn()
            try:
                existing = conn.execute(
                    "SELECT * FROM long_term_memories WHERE user_id = ? AND canonical_key = ? AND status = 'active' LIMIT 1",
                    (user_id, canonical_key),
                ).fetchone()
                if existing:
                    if existing["content"].strip() == content.strip():
                        conn.execute(
                            "UPDATE long_term_memories SET importance = MAX(importance, ?), updated_at = ? WHERE memory_id = ?",
                            (importance, now, existing["memory_id"]),
                        )
                        conn.commit()
                        return {"action": "deduped", "memory_id": existing["memory_id"], "conflict_resolved": None, "content": content, "category": category}
                    # Mark older conflicting fact as superseded
                    conn.execute(
                        "UPDATE long_term_memories SET status = 'superseded', updated_at = ? WHERE memory_id = ?",
                        (now, existing["memory_id"]),
                    )
                    conflict_resolved = f"已更新冲突记忆：{existing['content']} → {content}"
                mid = f"mem_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO long_term_memories(memory_id, user_id, category, content, canonical_key, importance, status, source_session_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                    """,
                    (mid, user_id, category, content, canonical_key, importance, source_session_id, now, now),
                )
                conn.commit()
                return {
                    "action": "updated" if conflict_resolved else "created",
                    "memory_id": mid,
                    "conflict_resolved": conflict_resolved,
                    "content": content,
                    "category": category,
                }
            finally:
                conn.close()

    def list_long_term_memories(self, user_id: str = "default_user", include_superseded: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                if include_superseded:
                    rows = conn.execute(
                        "SELECT * FROM long_term_memories WHERE user_id = ? ORDER BY updated_at DESC",
                        (user_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM long_term_memories WHERE user_id = ? AND status = 'active' ORDER BY importance DESC, updated_at DESC",
                        (user_id,),
                    ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def delete_long_term_memory(self, memory_id: str) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.execute("DELETE FROM long_term_memories WHERE memory_id = ?", (memory_id,))
                conn.commit()
            finally:
                conn.close()

    # ---------- Reflections ----------
    def add_reflection(
        self,
        session_id: str,
        user_id: str,
        trace_id: str,
        emotion_shift: str,
        insight: str,
        memories_added: List[str],
        conflicts_resolved: List[str],
        follow_up_hint: str,
    ) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO reflections(session_id, user_id, trace_id, emotion_shift, insight, memories_added_json, conflicts_resolved_json, follow_up_hint, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        user_id,
                        trace_id,
                        emotion_shift,
                        insight,
                        json.dumps(memories_added, ensure_ascii=False),
                        json.dumps(conflicts_resolved, ensure_ascii=False),
                        follow_up_hint,
                        now,
                    ),
                )
                conn.commit()
                return {
                    "id": cur.lastrowid,
                    "session_id": session_id,
                    "trace_id": trace_id,
                    "emotion_shift": emotion_shift,
                    "insight": insight,
                    "memories_added": memories_added,
                    "conflicts_resolved": conflicts_resolved,
                    "follow_up_hint": follow_up_hint,
                    "created_at": now,
                }
            finally:
                conn.close()

    def list_reflections(self, session_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                if session_id:
                    rows = conn.execute(
                        "SELECT * FROM reflections WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                        (session_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM reflections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
                out = []
                for r in rows:
                    out.append(
                        {
                            "id": r["id"],
                            "session_id": r["session_id"],
                            "user_id": r["user_id"],
                            "trace_id": r["trace_id"],
                            "emotion_shift": r["emotion_shift"],
                            "insight": r["insight"],
                            "memories_added": json.loads(r["memories_added_json"] or "[]"),
                            "conflicts_resolved": json.loads(r["conflicts_resolved_json"] or "[]"),
                            "follow_up_hint": r["follow_up_hint"],
                            "created_at": r["created_at"],
                        }
                    )
                return out
            finally:
                conn.close()

    # ---------- HITL Approvals ----------
    def create_hitl_approval(
        self,
        session_id: str,
        trace_id: str,
        risk_level: str,
        trigger_reason: str,
        user_message: str,
        draft_response: str,
        recommended_cards: List[Dict[str, Any]],
        state_snapshot: Dict[str, Any],
    ) -> Dict[str, Any]:
        aid = f"hitl_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    """
                    INSERT INTO hitl_approvals(approval_id, session_id, trace_id, risk_level, trigger_reason, user_message, draft_response, recommended_cards_json, state_snapshot_json, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        aid,
                        session_id,
                        trace_id,
                        risk_level,
                        trigger_reason,
                        user_message,
                        draft_response,
                        json.dumps(recommended_cards, ensure_ascii=False),
                        json.dumps(state_snapshot, ensure_ascii=False),
                        now,
                    ),
                )
                conn.commit()
                return {
                    "approval_id": aid,
                    "session_id": session_id,
                    "trace_id": trace_id,
                    "risk_level": risk_level,
                    "trigger_reason": trigger_reason,
                    "user_message": user_message,
                    "draft_response": draft_response,
                    "recommended_cards": recommended_cards,
                    "status": "pending",
                    "created_at": now,
                }
            finally:
                conn.close()

    def get_hitl_approval(self, approval_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                r = conn.execute("SELECT * FROM hitl_approvals WHERE approval_id = ?", (approval_id,)).fetchone()
                if not r:
                    return None
                return {
                    "approval_id": r["approval_id"],
                    "session_id": r["session_id"],
                    "trace_id": r["trace_id"],
                    "risk_level": r["risk_level"],
                    "trigger_reason": r["trigger_reason"],
                    "user_message": r["user_message"],
                    "draft_response": r["draft_response"],
                    "recommended_cards": json.loads(r["recommended_cards_json"] or "[]"),
                    "state_snapshot": json.loads(r["state_snapshot_json"] or "{}"),
                    "status": r["status"],
                    "reviewer_note": r["reviewer_note"],
                    "final_response": r["final_response"],
                    "created_at": r["created_at"],
                    "resolved_at": r["resolved_at"],
                }
            finally:
                conn.close()

    def list_hitl_approvals(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM hitl_approvals WHERE status = ? ORDER BY created_at DESC LIMIT 30",
                        (status,),
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM hitl_approvals ORDER BY created_at DESC LIMIT 30").fetchall()
                out = []
                for r in rows:
                    out.append(
                        {
                            "approval_id": r["approval_id"],
                            "session_id": r["session_id"],
                            "trace_id": r["trace_id"],
                            "risk_level": r["risk_level"],
                            "trigger_reason": r["trigger_reason"],
                            "user_message": r["user_message"],
                            "draft_response": r["draft_response"],
                            "recommended_cards": json.loads(r["recommended_cards_json"] or "[]"),
                            "status": r["status"],
                            "reviewer_note": r["reviewer_note"],
                            "final_response": r["final_response"],
                            "created_at": r["created_at"],
                            "resolved_at": r["resolved_at"],
                        }
                    )
                return out
            finally:
                conn.close()

    def resolve_hitl_approval(self, approval_id: str, status: str, reviewer_note: str, final_response: str) -> None:
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "UPDATE hitl_approvals SET status = ?, reviewer_note = ?, final_response = ?, resolved_at = ? WHERE approval_id = ?",
                    (status, reviewer_note, final_response, now, approval_id),
                )
                conn.commit()
            finally:
                conn.close()

    # ---------- Regression Cases promoted from Traces ----------
    def add_regression_case(self, query: str, source_trace_id: str, expected_risk: str, expected_tools: List[str], note: str) -> Dict[str, Any]:
        cid = f"reg_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "INSERT INTO regression_cases(case_id, source_trace_id, query, expected_risk, expected_tools_json, note, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (cid, source_trace_id, query, expected_risk, json.dumps(expected_tools, ensure_ascii=False), note, now),
                )
                conn.commit()
                return {
                    "case_id": cid,
                    "source_trace_id": source_trace_id,
                    "query": query,
                    "expected_risk": expected_risk,
                    "expected_tools": expected_tools,
                    "note": note,
                    "created_at": now,
                }
            finally:
                conn.close()

    def list_regression_cases(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute("SELECT * FROM regression_cases ORDER BY created_at DESC LIMIT 50").fetchall()
                return [
                    {
                        "case_id": r["case_id"],
                        "source_trace_id": r["source_trace_id"],
                        "query": r["query"],
                        "expected_risk": r["expected_risk"],
                        "expected_tools": json.loads(r["expected_tools_json"] or "[]"),
                        "note": r["note"],
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()


memory_store = MemoryStore()
