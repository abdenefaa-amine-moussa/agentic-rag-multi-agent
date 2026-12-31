"""Re-télécharge le corpus depuis ses URL d'origine (voir data/corpus/sources.json).

Usage : python scripts/download_corpus.py
Le corpus est déjà fourni dans le dépôt ; ce script permet de le reconstituer à l'identique.
Pour le PDF Pro Git (≈ 19 Mo, 501 pages), on conserve uniquement les pages 34 à 43 du PDF
(chapitre 2 « Recording Changes to the Repository »).
"""
import _bootstrap  # noqa: F401
import json
import urllib.request

import pymupdf

import config

PDF_PAGE_RANGE = (34, 43)       # pages 1-indexées du PDF complet


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def main() -> None:
    config.CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for entry in json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8")):
        target = config.CORPUS_DIR / entry["file"]
        print(f"Téléchargement : {entry['url']}")
        data = download(entry["url"])
        if target.suffix == ".pdf":
            full = pymupdf.open(stream=data, filetype="pdf")
            excerpt = pymupdf.open()
            excerpt.insert_pdf(full, from_page=PDF_PAGE_RANGE[0] - 1, to_page=PDF_PAGE_RANGE[1] - 1)
            excerpt.save(target)
        else:
            target.write_bytes(data)
        print(f"  -> {target.name} écrit")


if __name__ == "__main__":
    main()
