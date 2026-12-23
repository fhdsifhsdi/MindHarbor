from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from app.config import DATA_DIR, settings
from app.llm.client import llm_client

try:
    from pymilvus import MilvusClient
except Exception:
    MilvusClient = None  # type: ignore[assignment]

RetrievalMode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]

STOPWORDS = {"的", "了", "吗", "呢", "啊", "吧", "我", "你", "他", "她", "它", "是", "在", "和", "有", "也", "就", "都", "很", "不", "去", "这", "那", "会", "要", "到", "说", "着"}


def tokenize_zh(text: str) -> List[str]:
    return [t.strip().lower() for t in jieba.cut_for_search(text) if t.strip() and t.strip() not in STOPWORDS]


def _content_fingerprint(docs: List[Dict[str, Any]], emb_model: str) -> str:
    h = hashlib.sha256()
    h.update(emb_model.encode("utf-8"))
    for d in docs:
        h.update(d["id"].encode("utf-8"))
        h.update(str(d.get("title", "")).encode("utf-8"))
        h.update(str(d.get("category", "")).encode("utf-8"))
        h.update("|".join(str(t) for t in d.get("tags", [])).encode("utf-8"))
        h.update(d["content"].encode("utf-8"))
    return h.hexdigest()[:16]


class HybridVectorStore:
    """
    Dual-mode vector & hybrid search engine:
    - Real Milvus adapter when VECTOR_BACKEND=milvus or auto-probe connects
      (collection auto-created, dense vectors upserted and queried through pymilvus)
    - Persistent local Dense (NumPy cosine) + Sparse (jieba + BM25Okapi) + RRF + Reranker
    - Live and offline-mock embedding caches are stored separately, so switching
      between live / mock never mixes vector spaces and mock mode stays network-free.
    """

    def __init__(self) -> None:
        self.docs: List[Dict[str, Any]] = []
        self.dense_matrix: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_corpus: List[List[str]] = []
        self.embedding_backend: str = "uninitialized"
        self.backend_name: str = "local_hybrid_bm25_rrf"
        self._milvus: Optional[Any] = None
        self._milvus_collection_ready: bool = False
        self._index_by_id: Dict[str, int] = {}
        self._indexed_mode: str = "uninitialized"  # live | mock
        self._cache_path: Path = DATA_DIR / "kb_vectors.npz"
        self._meta_path: Path = DATA_DIR / "kb_vectors_meta.json"
        self._mock_cache_path: Path = DATA_DIR / "kb_vectors_mock.npz"
        self._mock_meta_path: Path = DATA_DIR / "kb_vectors_mock_meta.json"
        self._init_milvus()

    def _init_milvus(self) -> None:
        if settings.vector_backend == "local" or MilvusClient is None:
            return
        try:
            client = MilvusClient(uri=settings.milvus_uri, timeout=1.5)
            client.list_collections()
            self._milvus = client
            self._milvus_collection_ready = False
            self.backend_name = "milvus+hybrid_rerank"
        except Exception:
            self._disable_milvus()

    def _disable_milvus(self) -> None:
        self._milvus = None
        self._milvus_collection_ready = False
        self.backend_name = "local_hybrid_bm25_rrf"

    def _cache_paths(self, mode: str) -> Tuple[Path, Path]:
        if mode == "mock":
            return self._mock_cache_path, self._mock_meta_path
        return self._cache_path, self._meta_path

    @staticmethod
    def _desired_mode() -> str:
        return "live" if llm_client.is_live else "mock"

    @staticmethod
    def _mode_of_backend(backend: str) -> str:
        if not backend or backend == "uninitialized":
            return "uninitialized"
        return "mock" if backend.startswith("mock") else "live"

    @staticmethod
    def _embedding_text(doc: Dict[str, Any]) -> str:
        return (
            f"标题：{doc['title']}\n分类：{doc['category']}\n"
            f"标签：{'，'.join(doc.get('tags', []))}\n内容：{doc['content']}"
        )

    # ---------- Milvus adapter (production mode, optional dependency) ----------
    def _ensure_milvus_collection(self, dim: int) -> bool:
        if self._milvus is None:
            return False
        if self._milvus_collection_ready:
            return True
        try:
            collection = settings.milvus_collection
            if not self._milvus.has_collection(collection):
                self._milvus.create_collection(
                    collection_name=collection,
                    dimension=dim,
                    primary_field_name="id",
                    vector_field_name="vector",
                    id_type="string",
                    metric_type="COSINE",
                    auto_id=False,
                )
            self._milvus_collection_ready = True
            return True
        except Exception:
            self._disable_milvus()
            return False

    def _milvus_upsert(self, docs: List[Dict[str, Any]], vectors: np.ndarray) -> None:
        if self._milvus is None or vectors is None or not docs:
            return
        try:
            if not self._ensure_milvus_collection(int(vectors.shape[1])):
                return
            rows = [
                {"id": docs[i]["id"], "vector": vectors[i].astype(float).tolist()}
                for i in range(len(docs))
            ]
            batch = 100
            for i in range(0, len(rows), batch):
                self._milvus.upsert(collection_name=settings.milvus_collection, data=rows[i : i + batch])
        except Exception:
            self._disable_milvus()

    def _milvus_search(self, query_vector: np.ndarray, limit: int) -> Optional[Dict[int, float]]:
        if self._milvus is None:
            return None
        try:
            res = self._milvus.search(
                collection_name=settings.milvus_collection,
                data=[query_vector.astype(float).tolist()],
                limit=max(1, limit),
                output_fields=["id"],
            )
            hits = res[0] if res else []
            scores: Dict[int, float] = {}
            for hit in hits:
                if isinstance(hit, dict):
                    doc_id, distance = hit.get("id"), hit.get("distance", 0.0)
                else:
                    doc_id, distance = getattr(hit, "id", None), getattr(hit, "distance", 0.0)
                idx = self._index_by_id.get(str(doc_id))
                if idx is not None:
                    scores[idx] = float(distance)
            return scores
        except Exception:
            self._disable_milvus()
            return None

    async def index_knowledge_base(
        self,
        docs: List[Dict[str, Any]],
        force_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.docs = docs
        self._index_by_id = {d["id"]: i for i, d in enumerate(docs)}
        self.tokenized_corpus = [
            tokenize_zh(f"{d['title']} {d['category']} {' '.join(d.get('tags', []))} {d['content']}")
            for d in docs
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        # Live and mock use isolated caches so runtime mode switches never mix vector spaces.
        mode = force_mode or self._desired_mode()
        target_emb_model = settings.embedding_model if mode == "live" else "mock_hash_1024"
        fp = _content_fingerprint(docs, target_emb_model)
        cache_path, meta_path = self._cache_paths(mode)

        # Load cached dense embeddings if fingerprint matches
        if cache_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("fingerprint") == fp and meta.get("count") == len(docs):
                    loaded = np.load(str(cache_path))
                    self.dense_matrix = loaded["vectors"]
                    self.embedding_backend = meta.get("embedding_backend", target_emb_model)
                    self._indexed_mode = self._mode_of_backend(self.embedding_backend)
                    if mode == "live" and self._milvus is not None:
                        self._milvus_upsert(docs, self.dense_matrix)
                    return {
                        "count": len(docs),
                        "embedding_backend": self.embedding_backend,
                        "cached": True,
                        "mode": mode,
                        "vector_backend": self.backend_name,
                    }
            except Exception:
                pass

        # Compute fresh embeddings
        texts = [self._embedding_text(d) for d in docs]
        used_model = target_emb_model
        effective_mode = mode
        if mode == "mock":
            from app.llm.client import _mock_embed
            vecs = (
                np.stack([_mock_embed(t, settings.embedding_dim) for t in texts], axis=0)
                if texts
                else np.zeros((0, settings.embedding_dim), dtype=np.float32)
            )
            used_model = "mock_hash_1024"
        else:
            try:
                vecs, used_model = await llm_client.embed_texts(texts)
                if str(used_model).startswith("mock"):
                    # No live credentials / client fell back to hash vectors: keep it consistent
                    # and do not write them into the live-model cache.
                    effective_mode = "mock"
            except Exception:
                # Graceful fallback to deterministic hash vectors if the API temporarily fails.
                # Do NOT persist fallback vectors into the live cache.
                from app.llm.client import _mock_embed
                vecs = np.stack([_mock_embed(t, settings.embedding_dim) for t in texts], axis=0)
                used_model = "mock_hash_1024_fallback"
                effective_mode = "mock"

        self.dense_matrix = vecs
        self.embedding_backend = used_model
        self._indexed_mode = effective_mode
        if effective_mode == mode:
            try:
                np.savez_compressed(str(cache_path), vectors=vecs)
                meta_path.write_text(
                    json.dumps(
                        {
                            "fingerprint": _content_fingerprint(docs, used_model),
                            "count": len(docs),
                            "embedding_backend": used_model,
                            "dim": int(vecs.shape[1]),
                            "updated_at": time.time(),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
        if mode == "live" and effective_mode == "live" and self._milvus is not None:
            self._milvus_upsert(docs, vecs)

        return {
            "count": len(docs),
            "embedding_backend": self.embedding_backend,
            "cached": False,
            "mode": mode,
            "vector_backend": self.backend_name,
        }

    async def ensure_embedding_mode(self, target_mode: Optional[str] = None) -> Dict[str, Any]:
        """Loads/rebuilds the dense index so it matches the active live/mock runtime mode."""
        if not self.docs:
            return {"count": 0, "embedding_backend": self.embedding_backend, "mode": self._indexed_mode}
        desired = target_mode or self._desired_mode()
        if self._mode_of_backend(self.embedding_backend) == desired and self._indexed_mode == desired:
            return {
                "count": len(self.docs),
                "embedding_backend": self.embedding_backend,
                "mode": self._indexed_mode,
                "switched": False,
            }
        info = await self.index_knowledge_base(self.docs, force_mode=desired)
        info["switched"] = True
        return info

    async def search(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        category_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not self.docs or self.dense_matrix is None or self.bm25 is None:
            return {"items": [], "mode": mode, "latency_ms": 0.0, "rerank_model": "none", "degraded": False}

        n = len(self.docs)
        allowed = {
            i for i, d in enumerate(self.docs)
            if not category_filter or d.get("category") == category_filter
        }

        # 1. Dense scoring
        dense_scores = np.zeros(n, dtype=np.float32)
        used_emb = self.embedding_backend
        dense_backend = "local_numpy"
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            from app.llm.client import _mock_embed
            qv = None
            if self.embedding_backend.startswith("mock"):
                qv = _mock_embed(query, self.dense_matrix.shape[1])
            elif llm_client.is_live:
                try:
                    q_mat, used_emb = await llm_client.embed_texts([query], force_live=True)
                    qv = q_mat[0]
                    if qv.shape[0] != self.dense_matrix.shape[1]:
                        qv = _mock_embed(query, self.dense_matrix.shape[1])
                except Exception:
                    # Never fail the whole retrieval when the embedding API is down.
                    qv = _mock_embed(query, self.dense_matrix.shape[1])
                    used_emb = "mock_fallback"
            else:
                # Offline safety: Mock mode never performs network embedding calls.
                qv = _mock_embed(query, self.dense_matrix.shape[1])
                used_emb = "mock_hash_query"

            # Production Milvus path: dense candidates come from Milvus when reachable.
            milvus_scores: Optional[Dict[int, float]] = None
            if self._milvus is not None and not self.embedding_backend.startswith("mock"):
                pool = max(20, top_k * 4) if mode == "dense" else max(16, top_k * 3)
                milvus_scores = self._milvus_search(qv, pool)
            if milvus_scores is not None:
                dense_scores[:] = -1e9
                for idx, score in milvus_scores.items():
                    dense_scores[idx] = score
                dense_backend = "milvus"
            else:
                dense_scores = self.dense_matrix @ qv

        # 2. Sparse BM25 scoring
        sparse_scores = np.zeros(n, dtype=np.float32)
        if mode in ("sparse", "hybrid", "hybrid_rerank"):
            q_tokens = tokenize_zh(query)
            if q_tokens:
                raw_bm25 = np.array(self.bm25.get_scores(q_tokens), dtype=np.float32)
                max_b = float(raw_bm25.max()) if raw_bm25.size else 0.0
                if max_b > 0:
                    sparse_scores = raw_bm25 / max_b

        dense_ranked = [i for i in np.argsort(-dense_scores) if i in allowed]
        sparse_ranked = [i for i in np.argsort(-sparse_scores) if i in allowed]

        # 3. RRF Fusion
        rrf_k = 60.0
        rrf_scores: Dict[int, float] = {}
        if mode == "dense":
            candidates = dense_ranked[:top_k]
            for i in candidates:
                rrf_scores[i] = float(dense_scores[i])
        elif mode == "sparse":
            candidates = sparse_ranked[:top_k]
            for i in candidates:
                rrf_scores[i] = float(sparse_scores[i])
        else:
            pool_size = max(16, top_k * 3)
            for rank, idx in enumerate(dense_ranked[:pool_size]):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
            for rank, idx in enumerate(sparse_ranked[:pool_size]):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
            fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
            candidates = [i for i, _ in fused[: (pool_size if mode == "hybrid_rerank" else top_k)]]

        # 4. Rerank (with graceful Harness degradation on failure)
        rerank_scores: Dict[int, float] = {}
        rerank_model = "none"
        degraded = False
        degrade_reason = ""
        final_indices = candidates[:top_k]

        if mode == "hybrid_rerank" and candidates:
            passages = [f"{self.docs[i]['title']}（{self.docs[i]['category']}）：{self.docs[i]['content']}" for i in candidates]
            try:
                ranked, rerank_model = await llm_client.rerank(query=query, documents=passages, top_n=top_k)
                final_indices = [candidates[pos] for pos, _ in ranked]
                for pos, score in ranked:
                    rerank_scores[candidates[pos]] = score
            except Exception as e:
                degraded = True
                degrade_reason = str(e)
                rerank_model = "degraded_to_rrf"
                final_indices = candidates[:top_k]

        items: List[Dict[str, Any]] = []
        for rank, idx in enumerate(final_indices, start=1):
            doc = self.docs[idx]
            final_score = rerank_scores.get(idx, rrf_scores.get(idx, 0.0))
            items.append(
                {
                    "rank": rank,
                    "id": doc["id"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "tags": doc.get("tags", []),
                    "content": doc["content"],
                    "dense_score": round(float(dense_scores[idx]), 4),
                    "sparse_score": round(float(sparse_scores[idx]), 4),
                    "rrf_score": round(float(rrf_scores.get(idx, 0.0)), 4),
                    "rerank_score": round(float(rerank_scores[idx]), 4) if idx in rerank_scores else None,
                    "final_score": round(float(final_score), 4),
                }
            )

        return {
            "items": items,
            "mode": mode,
            "embedding_model": used_emb,
            "dense_backend": dense_backend,
            "rerank_model": rerank_model,
            "vector_backend": self.backend_name,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "degraded": degraded,
            "degrade_reason": degrade_reason,
        }

    def search_memories_lexical(self, query: str, memories: List[Dict[str, Any]], top_k: int = 4) -> List[Dict[str, Any]]:
        if not memories:
            return []
        q_tokens = set(tokenize_zh(query))
        scored = []
        for m in memories:
            m_tokens = set(tokenize_zh(f"{m['category']} {m['content']}"))
            overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            score = round(0.55 * overlap + 0.45 * float(m.get("importance", 0.7)), 4)
            scored.append({**m, "relevance_score": score})
        scored.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored[:top_k]


vector_store = HybridVectorStore()
