from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import runtime_config, settings
from app.data.seed_loader import bootstrap_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("mindharbor")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Bootstrapping MindHarbor (mode=%s, model=%s)...", runtime_config.mode, runtime_config.llm_model)
    info = await bootstrap_data()
    logger.info("Knowledge base ready: %s", info)
    yield
    logger.info("MindHarbor shutting down.")


app = FastAPI(
    title="MindHarbor (心屿) — AI 多智能体情感陪伴与心理疏导系统",
    version="1.0.0",
    description="FastAPI + LangGraph + Hybrid RAG + Long/Short Memory + Trinity Agent Harness + Langfuse Observability",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "name": "MindHarbor (心屿)",
        "mode": runtime_config.mode,
        "model": runtime_config.llm_model,
        "docs": "/docs",
        "health": "/api/health",
    }
