"""Teste le serveur MCP (Bonus +1 point) via le client stdio.

Usage :
    python scripts/test_mcp_server.py
"""
import _bootstrap  # noqa: F401
import json

import config
from database.init_db import init_database
from src.mcp_server.client import call_mcp_tool, list_mcp_tools


def main() -> None:
    if not config.SQL_DB_PATH.exists():
        init_database()

    print("1. Découverte des outils exposés par le serveur MCP...")
    tools = list_mcp_tools()
    print(f"   Outils MCP disponibles : {tools}")

    print("\n2. Appel MCP -> query_devops_sql (lecture seule valide)...")
    res_ok = call_mcp_tool(
        "query_devops_sql",
        {"sql_query": "SELECT name, status, k8s_namespace FROM services WHERE status = 'Degraded'"},
    )
    print(json.dumps(res_ok, indent=2, ensure_ascii=False))

    print("\n3. Appel MCP -> query_devops_sql (tentative DROP bloquée par le garde-fou)...")
    res_block = call_mcp_tool("query_devops_sql", {"sql_query": "DROP TABLE incidents"})
    print(json.dumps(res_block, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
