"""Agent 2 : Agent SQL (SQL Retrieval dynamique en lecture seule).

Transforme une sous-requête en langage naturel en requête SQLite (JOIN, WHERE, GROUP BY,
agrégations), vérifie la lecture seule via `guardrails.validate_readonly_sql`,
exécute sur `data/devops_projects.db` (en mode `ro` ou via le serveur MCP) et s'auto-corrige
en cas d'erreur SQL.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

import config
from .guardrails import validate_readonly_sql

SCHEMA_DESCRIPTION = """
Base SQLite `devops_projects.db` — 3 tables liées par clés étrangères :
1. teams(
     team_id INTEGER PK,
     name TEXT UNIQUE,         -- ex: 'Platform K8s', 'Backend Python', 'DevTools & Git', 'Data Engineering'
     lead TEXT,
     location TEXT,            -- ex: 'Tunis', 'Sousse', 'Sfax'
     budget_eur INTEGER
   )
2. services(
     service_id INTEGER PK,
     name TEXT UNIQUE,         -- ex: 'api-gateway', 'pod-autoscaler', 'auth-service', 'billing-worker', ...
     team_id INTEGER FK -> teams.team_id,
     language TEXT,            -- 'Python', 'Go'
     python_version TEXT,      -- '3.10', '3.11', '3.12' ou NULL
     k8s_namespace TEXT,       -- 'prod-ingress', 'kube-system', 'prod-backend', 'prod-devtools', 'prod-data'
     replicas INTEGER,
     git_repo TEXT,
     status TEXT,              -- 'Healthy', 'Degraded', 'Maintenance'
     last_deploy_date TEXT
   )
3. incidents(
     incident_id INTEGER PK,
     service_id INTEGER FK -> services.service_id,
     title TEXT,
     category TEXT,            -- 'Kubernetes', 'Python', 'Git', 'Network'
     severity TEXT,            -- 'P1', 'P2', 'P3'
     status TEXT,              -- 'Open', 'Investigating', 'Resolved'
     duration_minutes INTEGER,
     reported_at TEXT,
     root_cause TEXT
   )
"""


def _record_usage(resp: Any, metrics: dict[str, Any] | None) -> None:
    if metrics is None:
        return
    usage = getattr(resp, "usage_metadata", None) or {}
    metrics["input_tokens"] = metrics.get("input_tokens", 0) + int(usage.get("input_tokens", 0))
    metrics["output_tokens"] = metrics.get("output_tokens", 0) + int(usage.get("output_tokens", 0))
    metrics["llm_calls"] = metrics.get("llm_calls", 0) + 1


class SQLAgent:
    """Agent spécialisé dans l'interrogation SQL dynamique en lecture seule."""

    def __init__(self, llm, db_path: Path = config.SQL_DB_PATH, use_mcp: bool = config.USE_MCP):
        self.llm = llm
        self.db_path = Path(db_path)
        self.use_mcp = use_mcp

    @staticmethod
    def _extract_sql(text: str) -> str:
        match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        raw = match.group(1) if match else text
        return raw.strip()

    def _execute_readonly(self, sql: str) -> tuple[list[str], list[dict[str, Any]], bool]:
        if self.use_mcp:
            try:
                from src.mcp_server.client import call_mcp_tool

                mcp_res = call_mcp_tool("query_devops_sql", {"sql_query": sql})
                if mcp_res.get("ok"):
                    payload = mcp_res["data"]
                    if payload.get("error"):
                        raise RuntimeError(payload["error"])
                    rows = payload.get("rows", [])
                    cols = list(rows[0].keys()) if rows else []
                    return cols, rows, True
            except Exception:
                pass

        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Base SQL introuvable ({self.db_path}). Lancez `python database/init_db.py`."
            )
        uri = f"file:{self.db_path.resolve()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(sql)
            fetched = cur.fetchmany(config.MAX_SQL_ROWS)
            cols = [d[0] for d in (cur.description or [])]
            return cols, [dict(r) for r in fetched], False

    def run(self, query: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        """Génère, valide et exécute une requête SQL SELECT (avec 1 tentative d'auto-correction)."""
        t0 = time.perf_counter()
        last_error = ""
        sql_query = ""
        columns: list[str] = []
        rows: list[dict[str, Any]] = []
        via_mcp = False

        sys_prompt = (
            "Tu es un expert SQLite. Génère UNIQUEMENT une requête SQL SELECT valide en lecture seule "
            "(utilisant JOIN, WHERE, GROUP BY, COUNT, AVG, SUM, ORDER BY si pertinent) pour répondre "
            "à la question. N'ajoute aucun texte explicatif autour de la requête.\n"
            "Conseils : utilise LOWER(...) LIKE '%...%' pour les filtres textuels souples.\n"
            + SCHEMA_DESCRIPTION
        )

        for _attempt in range(2):
            user_prompt = f"Question utilisateur : {query}"
            if last_error:
                user_prompt += (
                    f"\nLa requête précédente :\n{sql_query}\na échoué avec l'erreur : {last_error}\n"
                    "Corrige la requête SQL (SELECT uniquement)."
                )

            resp = self.llm.invoke([
                SystemMessage(content=sys_prompt),
                HumanMessage(content=user_prompt),
            ])
            _record_usage(resp, metrics)

            sql_query = self._extract_sql(getattr(resp, "content", str(resp)))
            is_valid, cleaned_or_err = validate_readonly_sql(sql_query)
            if not is_valid:
                last_error = cleaned_or_err
                continue

            sql_query = cleaned_or_err
            try:
                columns, rows, via_mcp = self._execute_readonly(sql_query)
                last_error = ""
                break
            except Exception as exc:
                last_error = str(exc)

        return {
            "agent": "sql_agent",
            "query": query,
            "sql": sql_query,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "via_mcp": via_mcp,
            "error": last_error,
            "sufficient": (not last_error) and len(rows) > 0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
