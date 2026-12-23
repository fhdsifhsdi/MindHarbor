from __future__ import annotations

import os
from pathlib import Path
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "backend" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    app_mode: Literal["live", "mock"] = "live"
    host: str = "127.0.0.1"
    port: int = 8000

    # LLM / Embedding / Rerank
    llm_api_key: str = ""
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen3.8-flash"
    router_model: str = "qwen3.8-flash"

    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "qwen3.7-text-embedding-flash"
    embedding_dim: int = 1024

    rerank_api_key: str = ""
    rerank_base_url: str = ""
    rerank_model: str = "qwen3.7-text-rerank"
    rerank_provider: Literal["dashscope", "openai_compat", "none"] = "dashscope"

    available_chat_models: str = "qwen3.8-flash,qwen4-35b-a3b,qwen3.8-max,qwen4-max,qwen3.7-plus,deepseek-v4.1-flash,glm-5.4"

    # Storage
    memory_backend: Literal["auto", "redis", "local"] = "auto"
    redis_url: str = "redis://localhost:6379/0"
    short_term_ttl_seconds: int = 604800

    vector_backend: Literal["auto", "milvus", "local"] = "auto"
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "mindharbor_kb"

    # Langfuse
    langfuse_enabled: bool = False
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # Harness defaults
    harness_max_steps: int = 4
    harness_max_tokens_per_turn: int = 3200
    harness_node_timeout_seconds: int = 25
    harness_max_retries: int = 2
    harness_context_token_budget: int = 2200
    harness_hitl_enabled: bool = True
    harness_reflection_enabled: bool = True

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def effective_rerank_api_key(self) -> str:
        return self.rerank_api_key or self.llm_api_key

    @property
    def chat_model_options(self) -> List[str]:
        return [m.strip() for m in self.available_chat_models.split(",") if m.strip()]

    @property
    def has_live_credentials(self) -> bool:
        key = (self.llm_api_key or "").strip()
        placeholder_keys = {"your_api_key_here", "your-api-key", "sk-xxx", "changeme", "replace-me"}
        return bool(key and self.llm_base_url and key.lower() not in placeholder_keys)


class RuntimeConfig(BaseModel):
    """Mutable runtime controls editable from the Harness Control Plane UI."""

    mode: Literal["live", "mock"] = "live"
    llm_model: str = "qwen3.8-flash"
    router_model: str = "qwen3.8-flash"
    retrieval_mode: Literal["hybrid_rerank", "hybrid", "dense", "sparse"] = "hybrid_rerank"
    top_k: int = 5
    max_steps: int = 4
    max_tokens_per_turn: int = 3200
    node_timeout_seconds: int = 25
    max_retries: int = 2
    context_token_budget: int = 2200
    hitl_enabled: bool = True
    reflection_enabled: bool = True
    strict_medical_guard: bool = True
    # Sandbox fault injection toggles for Harness resilience testing
    inject_tool_timeout: bool = False
    inject_rerank_failure: bool = False
    inject_loop_stress: bool = False


settings = Settings()

runtime_config = RuntimeConfig(
    mode=settings.app_mode if settings.has_live_credentials else "mock",
    llm_model=settings.llm_model,
    router_model=settings.router_model,
    max_steps=settings.harness_max_steps,
    max_tokens_per_turn=settings.harness_max_tokens_per_turn,
    node_timeout_seconds=settings.harness_node_timeout_seconds,
    max_retries=settings.harness_max_retries,
    context_token_budget=settings.harness_context_token_budget,
    hitl_enabled=settings.harness_hitl_enabled,
    reflection_enabled=settings.harness_reflection_enabled,
)
