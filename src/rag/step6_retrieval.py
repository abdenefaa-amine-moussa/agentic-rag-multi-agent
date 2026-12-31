"""ÉTAPE 6 - RETRIEVAL : vectoriser la question et retrouver les Top-k chunks pertinents.

Méthode : recherche vectorielle (plus proches voisins, similarité cosinus) dans ChromaDB.
"""
from __future__ import annotations

import config
from .models import RetrievedChunk


def retrieve(question: str, embedder, collection, top_k: int = config.TOP_K) -> list[RetrievedChunk]:
    query_vec = embedder.embed_queries([question])[0]
    result = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    retrieved: list[RetrievedChunk] = []
    for rank, (cid, doc, meta, dist) in enumerate(
        zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]),
        start=1,
    ):
        retrieved.append(RetrievedChunk(rank=rank, chunk_id=cid, text=doc, metadata=meta,
                                        score=round(1.0 - float(dist), 4)))   # distance cosinus -> similarité
    if config.MIN_SIMILARITY is not None:
        retrieved = [r for r in retrieved if r.score >= config.MIN_SIMILARITY]
    return retrieved
