"""Orchestration du pipeline : ingest() = étapes 1 à 5, ask() = étapes 6 à 8."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import config
from . import (step1_loading, step2_preprocessing, step3_chunking, step4_embeddings,
               step5_indexing, step6_retrieval, step7_augmentation, step8_generation)
from .models import RagAnswer


@dataclass
class IngestReport:
    sources: list = field(default_factory=list)
    parsed: list = field(default_factory=list)
    chunks: list = field(default_factory=list)
    embeddings_shape: tuple = ()
    stats: dict = field(default_factory=dict)
    seconds: float = 0.0


def ingest(embedder=None, corpus_dir=config.CORPUS_DIR, persist_dir=config.CHROMA_DIR,
           reset: bool = True) -> IngestReport:
    """Étapes 1 à 5 : charge le corpus, nettoie, découpe, vectorise et indexe."""
    started = time.time()
    sources = step1_loading.load_documents(corpus_dir)                    # 1. Loading
    parsed = step2_preprocessing.parse_documents(sources)                 # 2. Parsing & Preprocessing
    chunks = step3_chunking.chunk_documents(parsed)                       # 3. Chunking & Metadata
    embedder = embedder or step4_embeddings.Embedder()
    embeddings = step4_embeddings.embed_chunks(chunks, embedder)          # 4. Embeddings
    collection = step5_indexing.build_index(chunks, embeddings, persist_dir, reset)   # 5. Indexing
    return IngestReport(sources, parsed, chunks, tuple(embeddings.shape),
                        step5_indexing.index_stats(collection), round(time.time() - started, 1))


def ask(question: str, embedder, collection, top_k: int = config.TOP_K,
        llm=step8_generation.generate_answer) -> RagAnswer:
    """Étapes 6 à 8 : retrieval, augmentation du prompt, génération avec sources."""
    retrieved = step6_retrieval.retrieve(question, embedder, collection, top_k)      # 6. Retrieval
    messages = step7_augmentation.build_prompt(question, retrieved)                  # 7. Augmentation
    raw_answer = llm(messages)                                                       # 8. Generation
    if step8_generation.is_refusal(raw_answer):
        return RagAnswer(question, config.NO_ANSWER_MESSAGE, True, retrieved, [], messages)
    cited = step8_generation.extract_citations(raw_answer, retrieved)
    return RagAnswer(question, raw_answer, False, retrieved, cited, messages)
