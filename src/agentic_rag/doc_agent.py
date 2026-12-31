"""Agent 1 : Agent Documents (Document Retrieval).

Réutilise directement le retriever ChromaDB et le modèle d'embeddings du projet RAG précédent
(`src/rag/step4_embeddings.py`, `step5_indexing.py`, `step6_retrieval.py`),
avec possibilité d'appeler l'outil exposé par le serveur MCP (Bonus +1 point).
"""
from __future__ import annotations

import time
from typing import Any

import config
from src.rag import step4_embeddings, step5_indexing, step6_retrieval


class DocumentAgent:
    """Agent spécialisé dans la recherche sémantique sur le corpus technique interne."""

    def __init__(self, embedder=None, collection=None, use_mcp: bool = config.USE_MCP):
        self._embedder = embedder
        self._collection = collection
        self.use_mcp = use_mcp

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = step4_embeddings.Embedder()
        return self._embedder

    @property
    def collection(self):
        if self._collection is None:
            self._collection = step5_indexing.open_collection()
        return self._collection

    def run(self, query: str, top_k: int = config.TOP_K) -> dict[str, Any]:
        """Interroge le corpus documentaire et retourne les passages + métadonnées de qualité."""
        t0 = time.perf_counter()
        via_mcp = False
        error = ""
        chunks_data: list[dict[str, Any]] = []

        if self.use_mcp:
            try:
                from src.mcp_server.client import call_mcp_tool

                mcp_res = call_mcp_tool("search_documents", {"query": query, "top_k": top_k})
                if mcp_res.get("ok") and isinstance(mcp_res.get("data"), list):
                    chunks_data = mcp_res["data"]
                    via_mcp = True
            except Exception as exc:
                error = f"Fallback local (MCP indisponible : {exc})"
                via_mcp = False

        if not via_mcp:
            try:
                retrieved = step6_retrieval.retrieve(
                    query, self.embedder, self.collection, top_k=top_k
                )
                chunks_data = [
                    {
                        "rank": c.rank,
                        "chunk_id": c.chunk_id,
                        "score": c.score,
                        "source": c.metadata.get("source", "inconnu"),
                        "title": c.metadata.get("title", ""),
                        "page": c.metadata.get("page"),
                        "text": c.text,
                    }
                    for c in retrieved
                ]
            except Exception as exc:
                error = f"Erreur lors du retrieval documentaire : {exc}"

        best_score = max((c.get("score", 0.0) for c in chunks_data), default=0.0)
        sufficient = bool(chunks_data) and best_score >= config.DOC_RELEVANCE_THRESHOLD

        return {
            "agent": "doc_agent",
            "query": query,
            "via_mcp": via_mcp,
            "chunks": chunks_data,
            "best_score": round(best_score, 4),
            "sufficient": sufficient,
            "error": error,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
