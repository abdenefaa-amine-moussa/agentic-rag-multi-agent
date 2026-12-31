"""ÉTAPE 3 - CHUNKING & METADATA : découper le texte en chunks et conserver les métadonnées.

Fonction principale : chunk_documents()
- outil : RecursiveCharacterTextSplitter (LangChain Text Splitters) ;
- stratégie : découpage récursif (paragraphes -> lignes -> phrases -> mots), taille en caractères ;
- pour un PDF, chaque page est découpée séparément afin de conserver le numéro de page exact.

Métadonnées conservées pour chaque chunk :
  source (nom de fichier), doc_id, title, url, format, page (si disponible),
  chunk_index (position dans le document), chunk_id (identifiant unique).
"""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from .models import Chunk, ParsedDocument


def make_splitter(chunk_size: int = config.CHUNK_SIZE,
                  chunk_overlap: int = config.CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,                       # unité = caractères
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_documents(parsed_docs: list[ParsedDocument],
                    chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []

    for doc in parsed_docs:
        src = doc.source
        index = 0
        for page in doc.pages:
            for piece in splitter.split_text(page.text):
                piece = piece.strip()
                if len(piece) < config.MIN_CHUNK_CHARS:
                    continue
                metadata = {
                    "source": src.filename,
                    "doc_id": src.doc_id,
                    "title": src.title,
                    "url": src.url,
                    "format": src.fmt,
                    "chunk_index": index,
                }
                if page.page is not None:              # ChromaDB n'accepte pas les valeurs None
                    metadata["page"] = page.page
                chunks.append(Chunk(chunk_id=f"{src.doc_id}-{index:03d}", text=piece, metadata=metadata))
                index += 1
    return chunks
