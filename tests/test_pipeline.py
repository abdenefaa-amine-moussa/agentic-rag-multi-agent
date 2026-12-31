"""Tests automatiques (sans téléchargement de modèle ni appel réseau).

Un embedder « par hachage de mots » et un faux LLM remplacent le vrai modèle et Groq :
ils vérifient la plomberie du pipeline (formats, chunking, index, retrieval, refus, citations).
Lancer : python -m pytest tests -q
"""
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.rag import pipeline, step1_loading, step2_preprocessing, step3_chunking, step5_indexing
from src.rag.step7_augmentation import build_prompt


class HashEmbedder:
    """Embedder de test : sac de mots haché en 384 dimensions, normalisé."""
    dimension = 384

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dimension)
        for word in re.findall(r"[a-zà-ÿ0-9_.]+", text.lower()):
            v[zlib.crc32(word.encode()) % self.dimension] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_passages(self, texts):
        return np.array([self._vec(t) for t in texts])

    embed_queries = embed_passages


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    persist = tmp_path_factory.mktemp("chroma")
    report = pipeline.ingest(embedder=HashEmbedder(), persist_dir=persist)
    return report, step5_indexing.open_collection(persist)


def test_loading_finds_all_documents():
    docs = step1_loading.load_documents()
    assert len(docs) == 4
    assert {d.fmt for d in docs} == {"pdf", "rst", "md"}
    assert 15 <= sum(d.n_pages for d in docs) <= 40
    assert all(d.url.startswith("http") for d in docs)


def test_pdf_cleaning_removes_page_number_and_icons():
    raw = "Texte\u2009—\u2009utile \uf05a\nsuite\n28\n"
    assert step2_preprocessing.clean_pdf_text(raw) == "Texte — utile\nsuite"


def test_rst_cleaning_removes_markup():
    raw = ".. _tut-errors:\n\n*****\nTitre\n*****\n\nVoir :exc:`ValueError` et :ref:`texte <label>`::\n"
    cleaned = step2_preprocessing.clean_rst(raw)
    assert "ValueError" in cleaned and "texte" in cleaned
    assert ":exc:" not in cleaned and "_tut-errors" not in cleaned and "****" not in cleaned


def test_markdown_cleaning_removes_front_matter_and_shortcodes():
    raw = '---\ntitle: Pods\n---\n\n{{< glossary_tooltip text="containers" term_id="container" >}} et [lien](http://x)\n'
    cleaned = step2_preprocessing.clean_markdown(raw)
    assert cleaned == "containers et lien"


def test_chunks_have_metadata_and_respect_size():
    parsed = step2_preprocessing.parse_documents(step1_loading.load_documents())
    chunks = step3_chunking.chunk_documents(parsed)
    assert chunks and all(len(c.text) <= config.CHUNK_SIZE for c in chunks)
    assert all({"source", "doc_id", "chunk_id"} <= set(c.metadata) | {"chunk_id"} for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all("page" in c.metadata for c in chunks if c.metadata["format"] == "pdf")
    assert all("page" not in c.metadata for c in chunks if c.metadata["format"] != "pdf")


def test_index_stats(index):
    report, collection = index
    stats = step5_indexing.index_stats(collection)
    assert stats["vectors"] == len(report.chunks)
    assert stats["dimension"] == 384


def test_retrieval_then_prompt_and_citations(index):
    _, collection = index
    seen = {}

    def fake_llm(messages):
        seen["messages"] = messages
        return "Les fichiers suivis peuvent être non modifiés, modifiés ou indexés [1]."

    answer = pipeline.ask("tracked untracked modified staged git files states", HashEmbedder(), collection, 4, fake_llm)
    assert len(answer.retrieved) == 4
    assert answer.retrieved[0].metadata["source"] == "progit_recording_changes.pdf"
    assert answer.cited and answer.cited[0].rank == 1
    assert "[1] (source : progit_recording_changes.pdf, page" in seen["messages"][1]["content"]


def test_refusal_when_llm_signals_missing_information(index):
    _, collection = index
    answer = pipeline.ask("github actions ci/cd", HashEmbedder(), collection, 4,
                          lambda messages: config.NO_ANSWER_TOKEN)
    assert answer.refused and answer.cited == [] and answer.answer == config.NO_ANSWER_MESSAGE


def test_prompt_contains_question_and_all_chunks(index):
    _, collection = index
    from src.rag import step6_retrieval
    retrieved = step6_retrieval.retrieve("finally clause", HashEmbedder(), collection, 3)
    messages = build_prompt("Que fait finally ?", retrieved)
    assert "Que fait finally ?" in messages[1]["content"]
    assert all(f"[{c.rank}]" in messages[1]["content"] for c in retrieved)
