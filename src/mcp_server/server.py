"""Serveur MCP (Model Context Protocol) — Bonus (+1 point).

Expose trois outils standardisés via FastMCP (transport stdio) :
1. `search_documents(query, top_k)` : recherche vectorielle dans ChromaDB (corpus Git/Python/K8s)
2. `query_devops_sql(sql_query)`    : exécution SQL strictement en lecture seule sur devops_projects.db
3. `get_sql_schema()`               : retourne le schéma des tables relationnelles

Lancement manuel :
    python src/mcp_server/server.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP

import config
from src.agentic_rag.guardrails import validate_readonly_sql
from src.agentic_rag.sql_agent import SCHEMA_DESCRIPTION
from src.rag import step4_embeddings, step5_indexing, step6_retrieval

mcp = FastMCP("agentic-rag-devops-tools")

_EMBEDDER = None
_COLLECTION = None


@mcp.tool()
def search_documents(query: str, top_k: int = 4) -> list[dict]:
    """Recherche les Top-k passages les plus pertinents dans le corpus technique (Git, Python, Kubernetes)."""
    global _EMBEDDER, _COLLECTION
    if _EMBEDDER is None:
        _EMBEDDER = step4_embeddings.Embedder()
    if _COLLECTION is None:
        _COLLECTION = step5_indexing.open_collection()
    chunks = step6_retrieval.retrieve(query, _EMBEDDER, _COLLECTION, top_k=top_k)
    return [
        {
            "rank": c.rank,
            "chunk_id": c.chunk_id,
            "score": c.score,
            "source": c.metadata.get("source", ""),
            "title": c.metadata.get("title", ""),
            "page": c.metadata.get("page"),
            "text": c.text,
        }
        for c in chunks
    ]


@mcp.tool()
def query_devops_sql(sql_query: str) -> dict:
    """Exécute une requête SQL strictement en lecture seule (SELECT) sur la base DevOps."""
    ok, cleaned_or_err = validate_readonly_sql(sql_query)
    if not ok:
        return {"error": cleaned_or_err, "row_count": 0, "rows": []}

    uri = f"file:{config.SQL_DB_PATH.resolve()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(cleaned_or_err).fetchmany(config.MAX_SQL_ROWS)]
        return {"error": "", "row_count": len(rows), "rows": rows}
    except Exception as exc:
        return {"error": str(exc), "row_count": 0, "rows": []}


@mcp.tool()
def get_sql_schema() -> str:
    """Retourne le schéma relationnel de la base DevOps (teams, services, incidents)."""
    return SCHEMA_DESCRIPTION.strip()


if __name__ == "__main__":
    mcp.run(transport="stdio")
