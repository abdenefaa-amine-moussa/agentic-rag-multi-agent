"""Structures de données échangées entre les étapes du pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class SourceDocument:
    """Sortie de l'étape 1 (Loading)."""
    doc_id: str
    path: Path
    filename: str
    fmt: str                 # "pdf" | "rst" | "md" | "txt"
    title: str
    url: str
    license: str
    size_kb: float
    n_pages: int
    pages_estimated: bool    # True si le nombre de pages est une estimation (formats non paginés)


@dataclass
class PageText:
    page: Optional[int]      # numéro de page (1-indexé) ou None si le format n'est pas paginé
    text: str


@dataclass
class ParsedDocument:
    """Sortie de l'étape 2 (Parsing & Preprocessing)."""
    source: SourceDocument
    pages: list[PageText]
    raw_chars: int = 0       # nombre de caractères avant nettoyage
    clean_chars: int = 0     # nombre de caractères après nettoyage


@dataclass
class Chunk:
    """Sortie de l'étape 3 (Chunking & Metadata)."""
    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """Sortie de l'étape 6 (Retrieval)."""
    rank: int
    chunk_id: str
    text: str
    metadata: dict
    score: float             # similarité cosinus (1 = identique)


@dataclass
class RagAnswer:
    question: str
    answer: str
    refused: bool
    retrieved: list[RetrievedChunk]
    cited: list[RetrievedChunk]
    prompt_messages: list[dict]
