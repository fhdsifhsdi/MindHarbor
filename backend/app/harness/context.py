from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from app.config import runtime_config
from app.llm.client import estimate_tokens


def pack_context_window(
    messages: List[Dict[str, Any]],
    summary: str,
    memories: List[Dict[str, Any]],
    rag_docs: List[Dict[str, Any]],
    budget_tokens: int | None = None,
) -> Dict[str, Any]:
    """
    Context engineering harness:
    Enforces a strict token budget across long-term memory, RAG passages, summary,
    and recent dialogue turns, emitting compaction telemetry.
    """
    budget = budget_tokens or runtime_config.context_token_budget
    events: List[Dict[str, str]] = []

    mem_block = ""
    if memories:
        mem_lines = [f"- [{m['category']}] {m['content']}" for m in memories[:5]]
        mem_block = "【用户长期记忆画像】\n" + "\n".join(mem_lines)

    rag_block = ""
    if rag_docs:
        rag_lines = [f"- ({d['title']}|{d['category']}) {d['content'][:220]}" for d in rag_docs[:5]]
        rag_block = "【心理学循证知识证据】\n" + "\n".join(rag_lines)

    fixed_tokens = estimate_tokens(mem_block) + estimate_tokens(rag_block) + estimate_tokens(summary)
    remaining = max(320, budget - fixed_tokens)

    kept_turns: List[Dict[str, str]] = []
    used_turn_tokens = 0
    compacted_count = 0

    for msg in reversed(messages):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        t = estimate_tokens(content)
        if used_turn_tokens + t > remaining and len(kept_turns) >= 2:
            compacted_count += 1
            continue
        kept_turns.append({"role": role, "content": content})
        used_turn_tokens += t

    kept_turns.reverse()
    if compacted_count > 0:
        events.append(
            {
                "rule": "context_budget_compaction",
                "action": "compacted",
                "detail": f"上下文超出预算 ({budget} tokens)，已折叠 {compacted_count} 条早期消息并保留摘要",
                "severity": "info",
            }
        )

    return {
        "mem_block": mem_block,
        "rag_block": rag_block,
        "summary_block": f"【早期对话摘要】\n{summary}" if summary else "",
        "recent_messages": kept_turns,
        "budget_tokens": budget,
        "used_tokens": fixed_tokens + used_turn_tokens,
        "compacted_count": compacted_count,
        "events": events,
    }


def normalize_canonical_key(category: str, content: str) -> str:
    """Produces a stable canonical key for memory deduplication and conflict resolution."""
    c = content.lower()
    cat = (category or "").lower()
    preference_keywords = ["喜欢", "偏好", "有效", "呼吸", "冥想", "散步", "日记", "白噪音", "运动", "听歌"]
    if ("应对" in cat or "偏好" in cat) and any(k in c for k in preference_keywords):
        return "coping_preference"
    # 1) Content-based normalisation (specific user facts win over coarse categories)
    if any(k in c for k in ["睡眠", "失眠", "入睡", "睡不着", "几点睡", "熬夜", "凌晨", "早醒", "半夜", "多梦", "睡"]):
        return "sleep_status"
    if any(k in c for k in ["工作", "职场", "加班", "汇报", "领导", "同事", "换工作", "上班", "失业", "项目"]):
        return "work_context"
    if any(k in c for k in ["考研", "考试", "论文", "毕业", "学习", "备考", "学业"]):
        return "study_context"
    if any(k in c for k in ["伴侣", "分手", "失恋", "吵架", "感情", "亲密关系", "恋爱", "男友", "女友", "对象"]):
        return "relationship_status"
    if any(k in c for k in ["父母", "原生家庭", "妈妈", "爸爸", "家庭", "家人"]):
        return "family_context"
    if any(k in c for k in preference_keywords):
        return "coping_preference"
    # 2) Category-based fallback so system-generated / paraphrase memory still maps to the right slot
    if "睡眠" in cat or "睡" in cat:
        return "sleep_status"
    if "压力" in cat or "工作" in cat or "职场" in cat:
        return "work_context"
    if "学业" in cat or "学习" in cat:
        return "study_context"
    if "人际" in cat or "关系" in cat or "感情" in cat:
        return "relationship_status"
    if "家庭" in cat or "父母" in cat:
        return "family_context"
    if "应对" in cat or "偏好" in cat:
        return "coping_preference"
    if "情绪" in cat:
        return "emotion_pattern"
    short = re.sub(r"[^\u4e00-\u9fffa-z0-9]", "", c)[:16]
    return f"{category}_{short}"


def build_rolling_summary(old_summary: str, messages: List[Dict[str, Any]]) -> str:
    if len(messages) <= 6:
        return old_summary
    early = messages[:-4]
    user_points = [m["content"][:50] for m in early if m.get("role") == "user"][-3:]
    if not user_points:
        return old_summary
    summary_text = "用户此前倾诉过：" + "；".join(user_points)
    return summary_text[:260]
