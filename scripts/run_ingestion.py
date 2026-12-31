"""Exécute les étapes 1 à 5 du pipeline et affiche le résultat de CHAQUE étape (utile pour les captures de la fiche).

Usage : python scripts/run_ingestion.py
"""
import _bootstrap  # noqa: F401
import config
from src.rag import step1_loading, step2_preprocessing, step3_chunking, step4_embeddings, step5_indexing


def title(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def main() -> None:
    title("ÉTAPE 1 - LOADING : documents chargés")
    sources = step1_loading.load_documents()
    print(f"{'Document':34}{'Format':8}{'Pages':>8}{'Taille':>10}")
    for s in sources:
        pages = f"{s.n_pages}{'~' if s.pages_estimated else ''}"
        print(f"{s.filename:34}{s.fmt:8}{pages:>8}{s.size_kb:>8} Ko")
        print(f"   URL : {s.url}")
    total = sum(s.n_pages for s in sources)
    print(f"\nTotal : {len(sources)} documents, ~{total} pages (~ = estimation à {config.CHARS_PER_PAGE} car./page)")

    title("ÉTAPE 2 - PARSING & PREPROCESSING : extrait du texte nettoyé")
    parsed = step2_preprocessing.parse_documents(sources)
    for doc in parsed:
        first = doc.pages[0]
        print(f"\n--- {doc.source.filename} : {doc.raw_chars} car. extraits -> {doc.clean_chars} après nettoyage")
        print(first.text[:350].replace("\n", "\n    "))

    title("ÉTAPE 3 - CHUNKING & METADATA")
    chunks = step3_chunking.chunk_documents(parsed)
    print(f"chunk_size={config.CHUNK_SIZE} caractères | chunk_overlap={config.CHUNK_OVERLAP} caractères "
          f"| outil : RecursiveCharacterTextSplitter")
    print(f"Nombre total de chunks : {len(chunks)}")
    for s in sources:
        print(f"   {s.filename:34}{sum(1 for c in chunks if c.metadata['doc_id'] == s.doc_id):>4} chunks")
    shown = [c for c in chunks if c.metadata["format"] == "pdf" and len(c.text) > 400][1:3]
    for c in shown:
        print(f"\n[chunk] id={c.chunk_id}  ({len(c.text)} car.)\n  métadonnées : {c.metadata}\n  texte : {c.text[:300]!r}...")

    title("ÉTAPE 4 - EMBEDDINGS")
    print(f"Chargement du modèle {config.EMBEDDING_MODEL} (1er lancement : téléchargement ~470 Mo)...")
    embedder = step4_embeddings.Embedder()
    embeddings = step4_embeddings.embed_chunks(chunks, embedder)
    print(f"Matrice d'embeddings : {embeddings.shape}  (chunks x dimension)")

    title("ÉTAPE 5 - INDEXING & STORAGE")
    collection = step5_indexing.build_index(chunks, embeddings)
    stats = step5_indexing.index_stats(collection)
    print(f"Collection ChromaDB : {stats['collection']}")
    print(f"Vecteurs indexés    : {stats['vectors']}")
    print(f"Dimension           : {stats['dimension']}")
    print(f"Type d'index        : {stats['index_type']}")
    print(f"Stockage persistant : {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
