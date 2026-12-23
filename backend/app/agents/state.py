from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    session_id: str
    user_id: str
    user_message: str
    trace_id: str

    # Safety Harness
    risk_level: str
    injection_detected: bool
    medical_boundary: bool
    safety_reasons: List[str]
    requires_hitl: bool
    requires_hotline: bool
    hitl_approval_id: Optional[str]

    # Emotion Recognition
    emotion: Dict[str, Any]

    # Supervisor Dynamic Route
    route_plan: List[str]
    needs_action_agent: bool
    target_tools: List[str]
    rag_query: str
    route_reason: str

    # Memory & RAG Context
    short_term_history: List[Dict[str, Any]]
    session_summary: str
    recalled_memories: List[Dict[str, Any]]
    rag_results: List[Dict[str, Any]]
    rag_meta: Dict[str, Any]
    context_stats: Dict[str, Any]

    # Generation & ReAct Tools
    empathy_draft: str
    action_cards: List[Dict[str, Any]]
    tool_trace: List[Dict[str, Any]]
    final_response: str

    # Reflection
    reflection: Dict[str, Any]

    # Harness telemetry
    guardrail_events: List[Dict[str, Any]]
    budget_snapshot: Dict[str, Any]
    executed_nodes: List[str]
