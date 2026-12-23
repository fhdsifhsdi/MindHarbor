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
    from langfuse import Langfuse
except Exception:
    Langfuse = None  # type: ignore[assignment]


def infer_expected_tools(trace: Dict[str, Any]) -> List[str]:
    """
    Derives the tool-decision ground truth for a stored trace so that a trace can be
    promoted into the regression set with one click (no manual tool tagging needed).

    Rules:
    - HITL-paused high-risk turns always require the crisis hotline card;
    - Otherwise prefer the Supervisor's intended tools (stable even when a fault-injected
      tool timed out / was blocked by the loop detector);
    - Fall back to tools the action agent executed successfully;
    - Finally, high/medium risk without HITL still expects the hotline card.
    - Empathy-only / medical-boundary turns legitimately expect no tool.
    """
    route = trace.get("route") or []
    if "hitl_gate" in route or trace.get("status") == "hitl_paused":
        return ["crisis_hotline_card"]
    for span in trace.get("spans") or []:
        if span.get("name") != "supervisor_router":
            continue
        intended = (span.get("metadata") or {}).get("target_tools") or []
        planned: List[str] = []
        for tool in intended:
            if isinstance(tool, str) and tool and tool not in planned:
                planned.append(tool)
        if planned:
            return planned
    tools: List[str] = []
    for span in trace.get("spans") or []:
        if span.get("name") != "action_react_agent":
            continue
        for item in (span.get("metadata") or {}).get("tool_trace") or []:
            tool = item.get("tool")
            if tool and item.get("status") == "ok" and tool not in tools:
                tools.append(tool)
    if tools:
        return tools
    if trace.get("risk_level") in ("high", "medium"):
        return ["crisis_hotline_card"]
    return []


class TraceRecorder:
    """Active per-request trace context mirroring Langfuse Trace/Span hierarchy."""

    def __init__(
        self,
        store: "ObservabilityStore",
        session_id: str,
        user_message: str,
        model: str,
        mode: str,
        trace_id: Optional[str] = None,
    ) -> None:
        self.store = store
        self.trace_id = trace_id or f"tr_{uuid.uuid4().hex[:12]}"
        self.session_id = session_id
        self.user_message = user_message
        self.model = model
        self.mode = mode
        self.started_at = time.time()
        self._t0 = time.perf_counter()
        self.spans: List[Dict[str, Any]] = []
        self.guardrail_events: List[Dict[str, Any]] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.risk_level = "low"
        self.status = "running"
        self.route: List[str] = []

    def add_span(
        self,
        name: str,
        kind: str,
        start_offset_ms: float,
        duration_ms: float,
        input_summary: str = "",
        output_summary: str = "",
        tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        status: str = "ok",
        metadata: Optional[Dict[str, Any]] = None,
        parent_span_id: Optional[str] = None,
    ) -> str:
        span_id = f"sp_{uuid.uuid4().hex[:8]}"
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        span = {
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "name": name,
            "kind": kind,
            "start_offset_ms": round(start_offset_ms, 1),
            "duration_ms": round(duration_ms, 1),
            "input_summary": input_summary[:360],
            "output_summary": output_summary[:360],
            "tokens": tokens or (prompt_tokens + completion_tokens),
            "status": status,
            "metadata": metadata or {},
        }
        self.spans.append(span)
        return span_id

    def add_guardrail_event(self, rule: str, action: str, detail: str, severity: str = "info") -> None:
        self.guardrail_events.append(
            {
                "rule": rule,
                "action": action,
                "detail": detail,
                "severity": severity,
                "ts": time.time(),
            }
        )

    def offset_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def finalize(self, status: str = "completed", final_output: str = "") -> Dict[str, Any]:
        self.status = status
        total_ms = round((time.perf_counter() - self._t0) * 1000.0, 1)
        total_tokens = self.prompt_tokens + self.completion_tokens
        trace = {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "user_message": self.user_message[:300],
            "final_output": final_output[:500],
            "model": self.model,
            "mode": self.mode,
            "risk_level": self.risk_level,
            "route": self.route,
            "status": status,
            "total_latency_ms": total_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": total_tokens,
            "guardrail_events": self.guardrail_events,
            "spans": self.spans,
            "created_at": self.started_at,
        }
        self.store.save_trace(trace)
        return trace


class ObservabilityStore:
    """Local Langfuse-compatible trace persistence + optional real Langfuse Cloud forwarding."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (DATA_DIR / "mindharbor.db")
        self._lock = threading.Lock()
        self._langfuse = None
        self.backend_name = "local_langfuse_panel"
        self._init_langfuse()
        self._init_tables()

    def _init_langfuse(self) -> None:
        if settings.langfuse_enabled and Langfuse is not None and settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                self._langfuse = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                self.backend_name = "langfuse_cloud+local"
            except Exception:
                self._langfuse = None

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS traces (
                        trace_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        user_message TEXT NOT NULL,
                        final_output TEXT DEFAULT '',
                        model TEXT DEFAULT '',
                        mode TEXT DEFAULT 'live',
                        risk_level TEXT DEFAULT 'low',
                        route_json TEXT DEFAULT '[]',
                        status TEXT DEFAULT 'completed',
                        total_latency_ms REAL DEFAULT 0,
                        prompt_tokens INTEGER DEFAULT 0,
                        completion_tokens INTEGER DEFAULT 0,
                        total_tokens INTEGER DEFAULT 0,
                        guardrail_events_json TEXT DEFAULT '[]',
                        spans_json TEXT DEFAULT '[]',
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at DESC);

                    CREATE TABLE IF NOT EXISTS eval_runs (
                        run_id TEXT PRIMARY KEY,
                        mode TEXT DEFAULT 'live',
                        summary_json TEXT NOT NULL,
                        details_json TEXT NOT NULL,
                        created_at REAL NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def start_trace(self, session_id: str, user_message: str, model: str, mode: str) -> TraceRecorder:
        return TraceRecorder(self, session_id=session_id, user_message=user_message, model=model, mode=mode)

    def save_trace(self, trace: Dict[str, Any]) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO traces(
                        trace_id, session_id, user_message, final_output, model, mode,
                        risk_level, route_json, status, total_latency_ms,
                        prompt_tokens, completion_tokens, total_tokens,
                        guardrail_events_json, spans_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace["trace_id"],
                        trace["session_id"],
                        trace["user_message"],
                        trace.get("final_output", ""),
                        trace.get("model", ""),
                        trace.get("mode", "live"),
                        trace.get("risk_level", "low"),
                        json.dumps(trace.get("route", []), ensure_ascii=False),
                        trace.get("status", "completed"),
                        trace.get("total_latency_ms", 0.0),
                        trace.get("prompt_tokens", 0),
                        trace.get("completion_tokens", 0),
                        trace.get("total_tokens", 0),
                        json.dumps(trace.get("guardrail_events", []), ensure_ascii=False),
                        json.dumps(trace.get("spans", []), ensure_ascii=False),
                        trace.get("created_at", time.time()),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        # Optional Langfuse forwarding
        if self._langfuse is not None:
            try:
                lf_trace = self._langfuse.trace(
                    id=trace["trace_id"],
                    session_id=trace["session_id"],
                    name="mindharbor_turn",
                    input=trace["user_message"],
                    output=trace.get("final_output", ""),
                    metadata={"risk_level": trace.get("risk_level"), "route": trace.get("route")},
                )
                for sp in trace.get("spans", []):
                    lf_trace.span(
                        name=sp["name"],
                        input=sp.get("input_summary"),
                        output=sp.get("output_summary"),
                        metadata=sp.get("metadata", {}),
                    )
            except Exception:
                pass

    def list_traces(self, limit: int = 30, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                if session_id:
                    rows = conn.execute(
                        "SELECT * FROM traces WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                        (session_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
                return [self._row_to_trace(r) for r in rows]
            finally:
                conn.close()

    def get_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                r = conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
                return self._row_to_trace(r) if r else None
            finally:
                conn.close()

    def update_hitl_resolution(
        self,
        trace_id: str,
        action: str,
        reviewer_note: str,
        final_response: str,
    ) -> Optional[Dict[str, Any]]:
        """Marks a paused HITL trace as human-resolved and stores the reviewer audit event."""
        trace = self.get_trace(trace_id)
        if not trace:
            return None
        event = {
            "rule": "hitl_human_review",
            "action": action,
            "detail": f"人工审批完成：{action}" + (f" | 备注：{reviewer_note}" if reviewer_note else ""),
            "severity": "info",
            "ts": time.time(),
        }
        events = list(trace.get("guardrail_events") or []) + [event]
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "UPDATE traces SET status = ?, final_output = ?, guardrail_events_json = ? WHERE trace_id = ?",
                    ("hitl_resolved", final_response[:500], json.dumps(events, ensure_ascii=False), trace_id),
                )
                conn.commit()
            finally:
                conn.close()
        trace["status"] = "hitl_resolved"
        trace["final_output"] = final_response[:500]
        trace["guardrail_events"] = events
        return trace

    def _row_to_trace(self, r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "trace_id": r["trace_id"],
            "session_id": r["session_id"],
            "user_message": r["user_message"],
            "final_output": r["final_output"],
            "model": r["model"],
            "mode": r["mode"],
            "risk_level": r["risk_level"],
            "route": json.loads(r["route_json"] or "[]"),
            "status": r["status"],
            "total_latency_ms": r["total_latency_ms"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "total_tokens": r["total_tokens"],
            "guardrail_events": json.loads(r["guardrail_events_json"] or "[]"),
            "spans": json.loads(r["spans_json"] or "[]"),
            "created_at": r["created_at"],
        }

    def save_eval_run(self, run_id: str, mode: str, summary: Dict[str, Any], details: List[Dict[str, Any]]) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO eval_runs(run_id, mode, summary_json, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (run_id, mode, json.dumps(summary, ensure_ascii=False), json.dumps(details, ensure_ascii=False), time.time()),
                )
                conn.commit()
            finally:
                conn.close()

    def list_eval_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute("SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
                return [
                    {
                        "run_id": r["run_id"],
                        "mode": r["mode"],
                        "summary": json.loads(r["summary_json"]),
                        "details": json.loads(r["details_json"]),
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                conn.close()

    def get_metrics_overview(self) -> Dict[str, Any]:
        traces = self.list_traces(limit=100)
        if not traces:
            return {
                "total_traces": 0,
                "avg_latency_ms": 0.0,
                "avg_tokens": 0,
                "guardrail_triggers": 0,
                "hitl_paused": 0,
                "risk_distribution": {"low": 0, "medium": 0, "high": 0, "medical_boundary": 0},
            }
        latencies = [t["total_latency_ms"] for t in traces]
        tokens = [t["total_tokens"] for t in traces]
        gr_cnt = sum(len(t["guardrail_events"]) for t in traces)
        hitl_cnt = sum(1 for t in traces if str(t["status"]).startswith("hitl_"))
        risk_dist = {"low": 0, "medium": 0, "high": 0, "medical_boundary": 0}
        for t in traces:
            rl = t.get("risk_level", "low")
            risk_dist[rl] = risk_dist.get(rl, 0) + 1
        return {
            "total_traces": len(traces),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
            "avg_tokens": int(sum(tokens) / len(tokens)),
            "guardrail_triggers": gr_cnt,
            "hitl_paused": hitl_cnt,
            "risk_distribution": risk_dist,
        }


observability_store = ObservabilityStore()
