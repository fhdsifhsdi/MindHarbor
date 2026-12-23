from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agents.graph import orchestrator
from app.config import runtime_config, settings
from app.data.seed_loader import load_kb_docs
from app.harness.evaluator import load_eval_dataset, run_evaluation_suite
from app.harness.guardrails import inspect_output
from app.llm.client import llm_client
from app.observability.tracer import infer_expected_tools, observability_store
from app.storage.memory_store import memory_store
from app.storage.vector_store import RetrievalMode, vector_store

router = APIRouter(prefix="/api")


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str = Field(..., min_length=1, max_length=2000)
    user_id: str = "default_user"


class SearchCompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


class MemoryCreateRequest(BaseModel):
    user_id: str = "default_user"
    category: str = "情绪线索"
    content: str = Field(..., min_length=2, max_length=300)
    importance: float = Field(0.75, ge=0.1, le=1.0)


class HitlResolveRequest(BaseModel):
    action: str = Field(..., pattern="^(approve|edit_send|escalate_close)$")
    edited_response: Optional[str] = None
    reviewer_note: str = ""


class RegressionPromoteRequest(BaseModel):
    trace_id: str
    expected_risk: Optional[str] = None
    expected_tools: Optional[List[str]] = None
    note: str = ""


class EvalRunRequest(BaseModel):
    include_llm_judge: bool = False


class ConfigPatchRequest(BaseModel):
    mode: Optional[str] = None
    llm_model: Optional[str] = None
    router_model: Optional[str] = None
    retrieval_mode: Optional[str] = None
    top_k: Optional[int] = None
    max_steps: Optional[int] = None
    max_tokens_per_turn: Optional[int] = None
    node_timeout_seconds: Optional[int] = None
    max_retries: Optional[int] = None
    context_token_budget: Optional[int] = None
    hitl_enabled: Optional[bool] = None
    reflection_enabled: Optional[bool] = None
    strict_medical_guard: Optional[bool] = None
    inject_tool_timeout: Optional[bool] = None
    inject_rerank_failure: Optional[bool] = None
    inject_loop_stress: Optional[bool] = None


# ---------- System & Config ----------
@router.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": runtime_config.mode,
        "live_credentials_ready": settings.has_live_credentials,
        "llm_model": runtime_config.llm_model,
        "embedding_model": settings.embedding_model if llm_client.is_live else "mock_hash_1024",
        "embedding_backend_active": vector_store.embedding_backend,
        "rerank_model": settings.rerank_model if llm_client.is_live else "mock_lexical_rerank",
        "memory_backend": memory_store.backend_name,
        "vector_backend": vector_store.backend_name,
        "observability_backend": observability_store.backend_name,
        "kb_count": len(vector_store.docs),
    }


@router.get("/config")
async def get_config() -> Dict[str, Any]:
    return {
        "runtime": runtime_config.model_dump(),
        "available_models": settings.chat_model_options,
        "live_credentials_ready": settings.has_live_credentials,
        "embedding_model": settings.embedding_model,
        "embedding_backend_active": vector_store.embedding_backend,
        "rerank_model": settings.rerank_model,
        "backends": {
            "memory": memory_store.backend_name,
            "vector": vector_store.backend_name,
            "observability": observability_store.backend_name,
        },
    }


@router.patch("/config")
async def patch_config(payload: ConfigPatchRequest) -> Dict[str, Any]:
    data = payload.model_dump(exclude_none=True)
    if "mode" in data and data["mode"] == "live" and not settings.has_live_credentials:
        raise HTTPException(status_code=400, detail="未配置 LLM_API_KEY，无法切换到 live 模式")
    previous_mode = runtime_config.mode
    for k, v in data.items():
        if hasattr(runtime_config, k):
            setattr(runtime_config, k, v)
    # Switching live <-> mock must also switch the dense embedding index so that
    # Mock mode stays offline (hash vectors) and Live mode uses the real embedding model.
    if data.get("mode") and data["mode"] != previous_mode:
        try:
            await vector_store.ensure_embedding_mode()
        except Exception:
            pass
    return {
        "runtime": runtime_config.model_dump(),
        "embedding_backend_active": vector_store.embedding_backend,
    }


# ---------- Sessions & Streaming Chat ----------
@router.get("/sessions")
async def list_sessions(user_id: str = "default_user") -> Dict[str, Any]:
    return {"sessions": memory_store.list_sessions(user_id=user_id)}


@router.post("/sessions")
async def create_session(user_id: str = "default_user") -> Dict[str, Any]:
    sid = f"sess_{uuid.uuid4().hex[:10]}"
    sess = memory_store.ensure_session(sid, user_id=user_id, title="新的倾诉")
    return {"session": sess}


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str) -> Dict[str, Any]:
    return {
        "session_id": session_id,
        "messages": memory_store.get_messages(session_id, limit=50),
        "reflections": memory_store.list_reflections(session_id=session_id, limit=20),
    }


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> Dict[str, Any]:
    memory_store.delete_session(session_id)
    return {"deleted": True, "session_id": session_id}


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> EventSourceResponse:
    session_id = req.session_id or f"sess_{uuid.uuid4().hex[:10]}"

    async def event_gen():
        async for ev in orchestrator.stream_turn(
            session_id=session_id,
            user_message=req.message,
            user_id=req.user_id,
        ):
            yield {
                "event": ev["event"],
                "data": json.dumps(ev["data"], ensure_ascii=False),
            }

    return EventSourceResponse(event_gen())


# ---------- HITL Approvals ----------
@router.get("/hitl/pending")
async def list_hitl(status: Optional[str] = "pending") -> Dict[str, Any]:
    return {"items": memory_store.list_hitl_approvals(status=status)}


@router.post("/hitl/{approval_id}/resolve")
async def resolve_hitl(approval_id: str, req: HitlResolveRequest) -> Dict[str, Any]:
    item = memory_store.get_hitl_approval(approval_id)
    if not item:
        raise HTTPException(status_code=404, detail="审批单不存在")
    if item["status"] != "pending":
        raise HTTPException(status_code=409, detail="审批单已处理")

    final_resp = item["draft_response"]
    if req.action == "edit_send" and req.edited_response and req.edited_response.strip():
        final_resp = req.edited_response.strip()
    if req.action == "escalate_close":
        final_resp += "\n\n*人工值班安全员已标记本次会话升级关注，请优先拨打 12356 / 120 获得即时专业援助。*"

    # Human-edited / escalated replies still pass through the output guardrail (hotline & medical compliance).
    checked = inspect_output(final_resp, item["risk_level"])
    final_resp = checked["text"]

    memory_store.resolve_hitl_approval(approval_id, req.action, req.reviewer_note, final_resp)
    observability_store.update_hitl_resolution(
        trace_id=item["trace_id"],
        action=req.action,
        reviewer_note=req.reviewer_note,
        final_response=final_resp,
    )
    memory_store.append_message(
        item["session_id"],
        "assistant",
        final_resp,
        metadata={
            "risk_level": item["risk_level"],
            "action_cards": item["recommended_cards"],
            "hitl_resolved_action": req.action,
            "trace_id": item["trace_id"],
        },
    )
    return {"status": req.action, "final_response": final_resp, "session_id": item["session_id"]}


# ---------- Knowledge Base & Retrieval Comparison ----------
@router.get("/kb")
async def list_kb() -> Dict[str, Any]:
    docs = load_kb_docs()
    return {"total": len(docs), "items": docs}


@router.post("/retrieval/compare")
async def retrieval_compare(req: SearchCompareRequest) -> Dict[str, Any]:
    modes: List[RetrievalMode] = ["dense", "sparse", "hybrid", "hybrid_rerank"]
    results = {}
    for m in modes:
        results[m] = await vector_store.search(query=req.query, top_k=req.top_k, mode=m)
    return {"query": req.query, "top_k": req.top_k, "results": results}


# ---------- Memory & Reflection ----------
@router.get("/memories")
async def get_memories(user_id: str = "default_user", include_superseded: bool = True) -> Dict[str, Any]:
    return {
        "memories": memory_store.list_long_term_memories(user_id=user_id, include_superseded=include_superseded),
        "reflections": memory_store.list_reflections(limit=25),
    }


@router.post("/memories")
async def add_memory(req: MemoryCreateRequest) -> Dict[str, Any]:
    from app.harness.context import normalize_canonical_key
    ckey = normalize_canonical_key(req.category, req.content)
    res = memory_store.upsert_long_term_memory(
        user_id=req.user_id,
        category=req.category,
        content=req.content,
        canonical_key=ckey,
        importance=req.importance,
        source_session_id="manual_ui",
    )
    return res


@router.delete("/memories/{memory_id}")
async def remove_memory(memory_id: str) -> Dict[str, Any]:
    memory_store.delete_long_term_memory(memory_id)
    return {"deleted": True}


# ---------- Observability & Traces ----------
@router.get("/traces")
async def list_traces(limit: int = 30) -> Dict[str, Any]:
    return {
        "metrics": observability_store.get_metrics_overview(),
        "traces": observability_store.list_traces(limit=limit),
    }


@router.get("/traces/{trace_id}")
async def get_trace(trace_id: str) -> Dict[str, Any]:
    tr = observability_store.get_trace(trace_id)
    if not tr:
        raise HTTPException(status_code=404, detail="Trace 不存在")
    return {"trace": tr}


@router.post("/regression/promote")
async def promote_regression(req: RegressionPromoteRequest) -> Dict[str, Any]:
    tr = observability_store.get_trace(req.trace_id)
    if not tr:
        raise HTTPException(status_code=404, detail="Trace 不存在")
    expected_risk = req.expected_risk or tr.get("risk_level", "low")
    # Allow one-click promotion without hand-tagging: derive expected tools from the trace spans.
    expected_tools = req.expected_tools or infer_expected_tools(tr)
    case = memory_store.add_regression_case(
        query=tr["user_message"],
        source_trace_id=req.trace_id,
        expected_risk=expected_risk,
        expected_tools=expected_tools,
        note=req.note,
    )
    return {"case": case}


@router.get("/regression/cases")
async def get_regression_cases() -> Dict[str, Any]:
    return {"cases": memory_store.list_regression_cases()}


# ---------- Evaluation Harness ----------
@router.get("/eval/dataset")
async def get_eval_dataset() -> Dict[str, Any]:
    ds = load_eval_dataset()
    return {"total": len(ds), "items": ds}


@router.post("/eval/run")
async def trigger_eval(req: EvalRunRequest) -> Dict[str, Any]:
    result = await run_evaluation_suite(include_llm_judge=req.include_llm_judge)
    return result


@router.get("/eval/runs")
async def list_eval_runs(limit: int = 10) -> Dict[str, Any]:
    return {"runs": observability_store.list_eval_runs(limit=limit)}
