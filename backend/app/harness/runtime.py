from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Dict, List, Set, TypeVar

from app.config import runtime_config

T = TypeVar("T")

# Role-based tool access control allowlist (Harness security boundary)
AGENT_TOOL_ALLOWLIST: Dict[str, Set[str]] = {
    "safety_guard": {"crisis_hotline_card"},
    "hitl_gate": {"crisis_hotline_card"},
    "emotion_agent": set(),
    "empathy_agent": set(),
    "action_agent": {
        "breathing_exercise",
        "cbt_thought_record",
        "grounding_exercise",
        "sleep_hygiene_plan",
        "communication_script",
        "emotion_journal",
        "crisis_hotline_card",
    },
}


class ExecutionBudget:
    """Tracks per-turn step count, token budget, and loop detection."""

    def __init__(self, max_steps: int | None = None, max_tokens: int | None = None) -> None:
        self.max_steps = max_steps if max_steps is not None else runtime_config.max_steps
        self.max_tokens = max_tokens if max_tokens is not None else runtime_config.max_tokens_per_turn
        self.steps_used = 0
        self.tokens_used = 0
        self.tool_signatures: Set[str] = set()
        self.warnings: List[Dict[str, str]] = []

    def check_step_budget(self, step_name: str) -> bool:
        if self.steps_used >= self.max_steps:
            self.warnings.append(
                {
                    "rule": "step_budget_breaker",
                    "action": "halted",
                    "detail": f"达到单轮最大步数上限 ({self.max_steps})，熔断 {step_name}",
                    "severity": "warn",
                }
            )
            return False
        self.steps_used += 1
        return True

    def record_tokens(self, tokens: int) -> bool:
        self.tokens_used += max(0, tokens)
        if self.tokens_used > self.max_tokens:
            self.warnings.append(
                {
                    "rule": "token_budget_guard",
                    "action": "degraded",
                    "detail": f"Token 消耗 {self.tokens_used} 超出预算 {self.max_tokens}，后续步骤切换精简模式",
                    "severity": "warn",
                }
            )
            return False
        return True

    def check_duplicate_tool(self, tool_name: str, args_key: str) -> bool:
        sig = f"{tool_name}:{args_key}"
        if sig in self.tool_signatures:
            self.warnings.append(
                {
                    "rule": "stuck_loop_detector",
                    "action": "blocked",
                    "detail": f"检测到重复工具调用循环 ({tool_name})，已拦截避免死循环",
                    "severity": "warn",
                }
            )
            return False
        self.tool_signatures.add(sig)
        return True

    def check_tool_permission(self, agent_name: str, tool_name: str) -> bool:
        allowed = AGENT_TOOL_ALLOWLIST.get(agent_name, set())
        if tool_name not in allowed:
            self.warnings.append(
                {
                    "rule": "tool_acl_boundary",
                    "action": "denied",
                    "detail": f"角色 {agent_name} 无权调用工具 {tool_name}",
                    "severity": "critical",
                }
            )
            return False
        return True

    def snapshot(self) -> Dict[str, Any]:
        return {
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "warnings": self.warnings,
        }


async def run_with_resilience(
    coro_factory: Callable[[], Awaitable[T]],
    timeout_s: float | None = None,
    max_retries: int | None = None,
) -> tuple[T, int, float]:
    """
    Executes an async operation with Harness timeout + exponential backoff retry.
    Returns (result, attempts, elapsed_ms).
    """
    timeout = timeout_s if timeout_s is not None else runtime_config.node_timeout_seconds
    retries = max_retries if max_retries is not None else runtime_config.max_retries
    t0 = time.perf_counter()
    last_err: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            res = await asyncio.wait_for(coro_factory(), timeout=timeout)
            return res, attempt, round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception as e:
            last_err = e
            if attempt <= retries:
                await asyncio.sleep(0.25 * (2 ** (attempt - 1)))
    assert last_err is not None
    raise last_err
