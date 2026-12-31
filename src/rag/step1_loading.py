"""ÉTAPE 1 - LOADING : charger les fichiers documentaires du corpus.

Fonction principale : load_documents()
- lit le manifeste data/corpus/sources.json (titre, URL d'origine, licence) ;
- vérifie que chaque fichier existe et que son format est supporté ;
- calcule le nombre de pages (réel pour un PDF, estimé pour .rst/.md/.txt) ;
- accepte aussi les fichiers déposés dans data/corpus/ mais absents du manifeste.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pymupdf

import config
from .models import SourceDocument

SUPPORTED_FORMATS = {".pdf": "pdf", ".rst": "rst", ".md": "md", ".txt": "txt"}


def _read_manifest(manifest_path: Path) -> dict[str, dict]:
    if not manifest_path.exists():
        return {}
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {e["file"]: e for e in entries}


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def load_documents(corpus_dir: Path = config.CORPUS_DIR,
                   manifest_path: Path = config.MANIFEST_PATH) -> list[SourceDocument]:
    """Retourne la liste des documents du corpus (métadonnées + chemin du fichier)."""
    manifest = _read_manifest(manifest_path)
    documents: list[SourceDocument] = []

    for path in sorted(Path(corpus_dir).iterdir()):
        fmt = SUPPORTED_FORMATS.get(path.suffix.lower())
        if fmt is None:      # sources.json, fichiers temporaires, etc.
            continue
        info = manifest.get(path.name, {})

        if fmt == "pdf":
            with pymupdf.open(path) as pdf:
                n_pages, estimated = pdf.page_count, False
        else:
            n_chars = len(path.read_text(encoding="utf-8", errors="ignore"))
            n_pages, estimated = max(1, math.ceil(n_chars / config.CHARS_PER_PAGE)), True

        documents.append(SourceDocument(
            doc_id=_slugify(path.stem),
            path=path,
            filename=path.name,
            fmt=fmt,
            title=info.get("title", path.stem),
            url=info.get("url", ""),
            license=info.get("license", ""),
            size_kb=round(path.stat().st_size / 1024, 1),
            n_pages=n_pages,
            pages_estimated=estimated,
        ))

    if not documents:
        raise FileNotFoundError(f"Aucun document supporté trouvé dans {corpus_dir}")
    return documents
