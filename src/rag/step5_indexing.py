"""ÉTAPE 5 - INDEXING & STORAGE : indexer et stocker les vecteurs dans un vector store.

Vector store : ChromaDB (persistant sur disque dans data/chroma_db/).
Index : HNSW avec distance cosinus (metadata {"hnsw:space": "cosine"}).
"""
from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np

import config
from .models import Chunk


def get_client(persist_dir: Path = config.CHROMA_DIR):
    return chromadb.PersistentClient(path=str(persist_dir))


def build_index(chunks: list[Chunk], embeddings: np.ndarray,
                persist_dir: Path = config.CHROMA_DIR, reset: bool = True):
    """Crée la collection (en la réinitialisant si besoin) et y insère chunks + vecteurs."""
    if len(chunks) != len(embeddings):
        raise ValueError("Le nombre de chunks et d'embeddings doit être identique.")
    client = get_client(persist_dir)
    if reset:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    batch = 256
    for start in range(0, len(chunks), batch):
        part = slice(start, start + batch)
        collection.add(
            ids=[c.chunk_id for c in chunks[part]],
            documents=[c.text for c in chunks[part]],
            metadatas=[c.metadata for c in chunks[part]],
            embeddings=embeddings[part].tolist(),
        )
    return collection


def open_collection(persist_dir: Path = config.CHROMA_DIR):
    """Ouvre la collection existante (lève une exception si l'index n'a pas été construit)."""
    return get_client(persist_dir).get_collection(config.COLLECTION_NAME)


def index_stats(collection) -> dict:
    """Nombre de vecteurs indexés, dimension, type d'index."""
    count = collection.count()
    dim = None
    if count:
        sample = collection.get(limit=1, include=["embeddings"])
        dim = len(sample["embeddings"][0])
    space = (collection.metadata or {}).get("hnsw:space", "l2")
    return {"collection": collection.name, "vectors": count, "dimension": dim,
            "index_type": f"HNSW ({space})"}
