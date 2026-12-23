from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from app.storage.memory_store import memory_store
from app.storage.vector_store import vector_store

KB_PATH = Path(__file__).resolve().parent / "kb_psychology.json"


def load_kb_docs() -> List[Dict[str, Any]]:
    return json.loads(KB_PATH.read_text(encoding="utf-8"))


async def bootstrap_data() -> Dict[str, Any]:
    docs = load_kb_docs()
    idx_info = await vector_store.index_knowledge_base(docs)

    # Seed initial demo long-term memories only if empty (makes first impression rich)
    existing = memory_store.list_long_term_memories("default_user", include_superseded=True)
    if not existing:
        memory_store.upsert_long_term_memory(
            user_id="default_user",
            category="睡眠状态",
            content="工作压力大时容易在凌晨 1-2 点反复思绪反刍、难以入睡",
            canonical_key="sleep_status",
            importance=0.82,
            source_session_id="seed_profile",
        )
        memory_store.upsert_long_term_memory(
            user_id="default_user",
            category="应对偏好",
            content="偏好温柔简短的 4-7-8 呼吸引导与可立即执行的小步骤，不喜欢空泛说教",
            canonical_key="coping_preference",
            importance=0.88,
            source_session_id="seed_profile",
        )
        memory_store.upsert_long_term_memory(
            user_id="default_user",
            category="压力触发源",
            content="在临近重要汇报或需要拒绝他人请求时容易触发焦虑与内疚感",
            canonical_key="work_context",
            importance=0.76,
            source_session_id="seed_profile",
        )
    return idx_info
