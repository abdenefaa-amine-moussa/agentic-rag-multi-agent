"""Pose une question au pipeline Agentic RAG Multi-Agent en ligne de commande.

Usage :
    python scripts/ask_agentic_cli.py "Votre question" [--mcp]
"""
import _bootstrap  # noqa: F401
import argparse
import json

import config
from database.init_db import init_database
from src.agentic_rag.pipeline import AgenticRagPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI Agentic RAG Multi-Agent")
    parser.add_argument("question", help="Question à poser à l'assistant")
    parser.add_argument("--mcp", action="store_true", help="Utiliser le serveur MCP (Bonus)")
    args = parser.parse_args()

    if not config.SQL_DB_PATH.exists():
        init_database()

    pipe = AgenticRagPipeline(use_mcp=args.mcp)
    res = pipe.ask(args.question)

    print("\n" + "=" * 78)
    print(f"QUESTION : {args.question}")
    print(f"AGENTS   : {res.get('selected_agents', [])}")
    print(f"MÉTRIQUES: {res.get('metrics', {})}")
    print("=" * 78)
    print("\nRÉPONSE :\n")
    print(res.get("final_answer", ""))
    print("\nSOURCES :")
    for s in res.get("sources", []):
        print(f"  - {s}")
    print("\nTRACES D'EXÉCUTION :")
    print(json.dumps(res.get("traces", []), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
