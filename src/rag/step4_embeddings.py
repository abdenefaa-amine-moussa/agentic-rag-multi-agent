"""ÉTAPE 4 - EMBEDDINGS : transformer les chunks (et les questions) en vecteurs.

Modèle : intfloat/multilingual-e5-small (Sentence Transformers), vecteurs de dimension 384.
Ce modèle est multilingue : une question en français retrouve des passages en anglais.
La famille E5 impose un préfixe : "passage: " pour les documents, "query: " pour les questions.
Les vecteurs sont normalisés (norme 1) : le produit scalaire équivaut alors à la similarité cosinus.
"""
from __future__ import annotations

import numpy as np

import config


class Embedder:
    """Interface minimale : embed_passages() et embed_queries() (réutilisée par les tests)."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer   # import tardif (chargement lourd)
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = 512                          # évite la troncature des chunks

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        return self.model.encode(
            [prefix + t for t in texts],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, config.PASSAGE_PREFIX)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, config.QUERY_PREFIX)


def embed_chunks(chunks, embedder) -> np.ndarray:
    """Calcule la matrice (n_chunks, dimension) des embeddings des chunks."""
    return embedder.embed_passages([c.text for c in chunks])
