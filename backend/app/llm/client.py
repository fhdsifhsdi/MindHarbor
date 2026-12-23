from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
import jieba
import numpy as np
from openai import AsyncOpenAI

from app.config import runtime_config, settings


class LLMResponse:
    def __init__(
        self,
        content: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        model: str = "",
        latency_ms: float = 0.0,
        mode: str = "live",
    ) -> None:
        self.content = content
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens or (prompt_tokens + completion_tokens)
        self.model = model
        self.latency_ms = latency_ms
        self.mode = mode


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return max(1, int(cjk * 1.15 + other / 3.5))


def _mock_embed(text: str, dim: int = 1024) -> np.ndarray:
    """Deterministic lexical+bigram hash embedding for offline Mock mode."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [t.strip().lower() for t in jieba.cut(text) if t.strip()]
    if not tokens:
        tokens = [text.lower()]
    features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        h = int(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return None


class UnifiedLLMClient:
    """Unified adapter for DashScope/Bailian OpenAI-compatible LLM, Embedding & Rerank."""

    def __init__(self) -> None:
        self._chat_client: Optional[AsyncOpenAI] = None
        self._emb_client: Optional[AsyncOpenAI] = None

    def _get_chat_client(self) -> AsyncOpenAI:
        if self._chat_client is None:
            self._chat_client = AsyncOpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                timeout=runtime_config.node_timeout_seconds,
                max_retries=0,  # retries handled explicitly by Harness runtime
            )
        return self._chat_client

    def _get_emb_client(self) -> AsyncOpenAI:
        if self._emb_client is None:
            self._emb_client = AsyncOpenAI(
                api_key=settings.effective_embedding_api_key,
                base_url=settings.effective_embedding_base_url,
                timeout=20.0,
                max_retries=1,
            )
        return self._emb_client

    @property
    def is_live(self) -> bool:
        return runtime_config.mode == "live" and settings.has_live_credentials

    async def chat_text(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.65,
        max_tokens: int = 800,
        timeout: Optional[float] = None,
    ) -> LLMResponse:
        chosen_model = model or runtime_config.llm_model
        t0 = time.perf_counter()
        if not self.is_live:
            await asyncio.sleep(0.08)
            content = self._mock_chat(messages)
            p_tok = sum(estimate_tokens(m.get("content", "")) for m in messages)
            c_tok = estimate_tokens(content)
            return LLMResponse(
                content=content,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                model=f"mock:{chosen_model}",
                latency_ms=(time.perf_counter() - t0) * 1000,
                mode="mock",
            )

        client = self._get_chat_client()
        kwargs: Dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "qwen3" in chosen_model or "qwen4" in chosen_model:
            kwargs["extra_body"] = {"enable_thinking": False}
        try:
            resp = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),  # type: ignore[arg-type]
                timeout=timeout or runtime_config.node_timeout_seconds,
            )
        except Exception as e:
            if "extra_body" in kwargs and "enable_thinking" in str(e).lower():
                kwargs.pop("extra_body", None)
                resp = await asyncio.wait_for(
                    client.chat.completions.create(**kwargs),  # type: ignore[arg-type]
                    timeout=timeout or runtime_config.node_timeout_seconds,
                )
            else:
                raise
        content = resp.choices[0].message.content or ""
        usage = resp.usage
        p_tok = int(getattr(usage, "prompt_tokens", 0) or sum(estimate_tokens(m.get("content", "")) for m in messages))
        c_tok = int(getattr(usage, "completion_tokens", 0) or estimate_tokens(content))
        t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
        return LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            model=chosen_model,
            latency_ms=(time.perf_counter() - t0) * 1000,
            mode="live",
        )

    async def chat_json(
        self,
        messages: List[Dict[str, str]],
        fallback: Dict[str, Any],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 500,
        timeout: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], LLMResponse]:
        if not self.is_live:
            resp = LLMResponse(
                content=json.dumps(fallback, ensure_ascii=False),
                prompt_tokens=sum(estimate_tokens(m.get("content", "")) for m in messages),
                completion_tokens=estimate_tokens(json.dumps(fallback, ensure_ascii=False)),
                model=f"mock:{model or runtime_config.router_model}",
                latency_ms=25.0,
                mode="mock",
            )
            return fallback, resp

        resp = await self.chat_text(
            messages=messages,
            model=model or runtime_config.router_model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        parsed = _extract_json_block(resp.content)
        if parsed is None:
            return fallback, resp
        return parsed, resp

    async def chat_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 900,
    ) -> AsyncIterator[str]:
        if not self.is_live:
            text = self._mock_chat(messages)
            for i in range(0, len(text), 6):
                yield text[i : i + 6]
                await asyncio.sleep(0.025)
            return

        client = self._get_chat_client()
        chosen_model = model or runtime_config.llm_model
        kwargs: Dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if "qwen3" in chosen_model or "qwen4" in chosen_model:
            kwargs["extra_body"] = {"enable_thinking": False}
        try:
            stream = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        except Exception as e:
            if "extra_body" in kwargs and "enable_thinking" in str(e).lower():
                kwargs.pop("extra_body", None)
                stream = await client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
            else:
                raise
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    async def embed_texts(self, texts: List[str], force_live: bool = False) -> Tuple[np.ndarray, str]:
        if not texts:
            return np.zeros((0, settings.embedding_dim), dtype=np.float32), "empty"
        use_live = (self.is_live or force_live) and settings.has_live_credentials
        if not use_live:
            mat = np.stack([_mock_embed(t, settings.embedding_dim) for t in texts], axis=0)
            return mat, "mock_hash_1024"

        client = self._get_emb_client()
        all_vecs: List[List[float]] = []
        batch_size = 10  # DashScope safe batch limit
        for i in range(0, len(texts), batch_size):
            batch = [t[:2000] if t else " " for t in texts[i : i + batch_size]]
            resp = await client.embeddings.create(
                model=settings.embedding_model,
                input=batch,
            )
            sorted_data = sorted(resp.data, key=lambda x: x.index)
            all_vecs.extend([item.embedding for item in sorted_data])
        arr = np.array(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
        return arr, settings.embedding_model

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5,
    ) -> Tuple[List[Tuple[int, float]], str]:
        """Returns list of (original_doc_index, relevance_score) sorted desc."""
        if not documents:
            return [], "empty"
        if runtime_config.inject_rerank_failure:
            raise RuntimeError("Harness 故障注入：Reranker 服务模拟不可用 (503)")

        if not self.is_live or settings.rerank_provider == "none" or not settings.rerank_base_url:
            q_tokens = set(t.strip() for t in jieba.cut(query) if len(t.strip()) > 0)
            scored: List[Tuple[int, float]] = []
            for idx, doc in enumerate(documents):
                d_tokens = set(t.strip() for t in jieba.cut(doc) if len(t.strip()) > 0)
                overlap = len(q_tokens & d_tokens) / max(1, math.sqrt(len(q_tokens) * len(d_tokens)))
                scored.append((idx, round(min(0.99, overlap * 1.4), 4)))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_n], "mock_lexical_rerank"

        headers = {
            "Authorization": f"Bearer {settings.effective_rerank_api_key}",
            "Content-Type": "application/json",
        }
        if settings.rerank_provider == "dashscope":
            payload = {
                "model": settings.rerank_model,
                "input": {"query": query, "documents": documents},
                "parameters": {"top_n": min(top_n, len(documents)), "return_documents": False},
            }
        else:
            payload = {
                "model": settings.rerank_model,
                "query": query,
                "documents": documents,
                "top_n": min(top_n, len(documents)),
            }

        async with httpx.AsyncClient(timeout=15.0) as http:
            r = await http.post(settings.rerank_base_url, json=payload, headers=headers)
            r.raise_for_status()
            data = r.json()

        results = data.get("output", {}).get("results") if "output" in data else data.get("results", [])
        parsed = [(int(item["index"]), float(item["relevance_score"])) for item in results]
        parsed.sort(key=lambda x: x[1], reverse=True)
        return parsed[:top_n], settings.rerank_model

    def _mock_chat(self, messages: List[Dict[str, str]]) -> str:
        user_msg = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_msg = m.get("content", "")
                break
        if any(k in user_msg for k in ["睡不着", "失眠", "熬夜", "凌晨"]):
            return (
                "连续睡不着真的很耗神，越想快点睡着大脑反而越清醒，那种又累又烦躁的感觉太让人难受了。\n\n"
                "先不用强迫自己立刻入睡，今晚可以试试把“睡不着”的压力稍微放轻一点：如果躺床超过 20 分钟还是清醒，就起身在昏暗灯光下做点平淡的小事，等眼皮真正发沉再回去；也可以先做 5 分钟的睡前脑力倾倒，把还在脑海打转的事写到纸上。\n\n"
                "此刻你最担心的是明天精力不够，还是脑海里有具体放不下的事情？"
            )
        if any(k in user_msg for k in ["焦虑", "紧张", "心慌", "汇报", "发抖", "考试"]):
            return (
                "我能感觉到你现在整个人像拉满的弦一样紧绷，心跳加快、担心出错的感受确实非常压迫。\n\n"
                "先别急着把最坏的结果当成一定会发生的事实——此刻身体发紧，其实是大脑在提醒你“这件事我很在乎”。我们可以先帮神经系统降个温：试着跟着下方的呼吸卡片慢下来做 3 轮 4-7-8 呼吸，再把担心的事拆成此刻能做的一小步。\n\n"
                "如果把你此刻最担心的念头写下来，它具体是什么样的一句话？"
            )
        if any(k in user_msg for k in ["吵架", "伴侣", "同事", "拒绝", "委屈", "父母"]):
            return (
                "在关系里一边委屈一边还要顾及对方感受，心里肯定憋得很难受，也很消耗精力。\n\n"
                "情绪先被看见很重要，你不需要强迫自己立刻大度。我们可以用更温和但坚定的方式表达边界——先陈述客观事实，再说出你的真实感受和具体请求，而不是默默硬扛或瞬间爆发。\n\n"
                "你更想先梳理自己心里的委屈，还是我们一起拟一句更顺口的沟通开场白？"
            )
        return (
            "谢谢你愿意把此刻的感受说出来，我在这里认真听着。\n\n"
            "当你面对这些情绪时，感到累、迷茫或者无力都是很真实的反应，你不用马上逼自己“好起来”。我们可以一步一步来，先照顾好当下这一刻的感受，再一起看看有没有能让你稍微松一口气的小办法。\n\n"
            "今天是什么事情让你最消耗心力呢？"
        )

    def fallback_reply(self, messages: List[Dict[str, str]]) -> str:
        """Public deterministic fallback used by the Harness when live generation fails."""
        return self._mock_chat(messages)


llm_client = UnifiedLLMClient()
