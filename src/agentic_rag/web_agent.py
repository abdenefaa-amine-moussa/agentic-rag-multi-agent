"""Agent 3 : Agent Web (Web Search).

Interroge le Web pour récupérer des informations externes et actualisées
(ex. dernières versions stables, actualités techniques, outils hors corpus)
en identifiant systématiquement les titres et URLs des sources consultées.
"""
from __future__ import annotations

import time
from typing import Any

import config


class WebAgent:
    """Agent spécialisé dans la recherche Web externe avec traçabilité des sources."""

    def __init__(self, max_results: int = config.WEB_MAX_RESULTS, tavily_api_key: str = config.TAVILY_API_KEY):
        self.max_results = max_results
        self.tavily_api_key = tavily_api_key

    def _search_tavily(self, query: str) -> list[dict[str, str]]:
        import json
        import urllib.request

        payload = json.dumps({
            "api_key": self.tavily_api_key,
            "query": query,
            "max_results": self.max_results,
            "search_depth": "basic",
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [
            {
                "title": r.get("title", "Sans titre"),
                "url": r.get("url", ""),
                "snippet": r.get("content", ""),
            }
            for r in data.get("results", [])
        ]

    def _search_ddgs(self, query: str) -> list[dict[str, str]]:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=self.max_results))
        return [
            {
                "title": item.get("title", "Sans titre"),
                "url": item.get("href") or item.get("url", ""),
                "snippet": item.get("body") or item.get("snippet", ""),
            }
            for item in raw
        ]

    def run(self, query: str) -> dict[str, Any]:
        """Effectue une recherche Web et retourne les extraits avec leurs URLs."""
        t0 = time.perf_counter()
        results: list[dict[str, str]] = []
        provider = "tavily" if self.tavily_api_key else "duckduckgo"
        error = ""

        try:
            if self.tavily_api_key:
                results = self._search_tavily(query)
            else:
                results = self._search_ddgs(query)
        except Exception as exc:
            error = f"Erreur de recherche Web ({provider}) : {exc}"

        return {
            "agent": "web_agent",
            "query": query,
            "provider": provider,
            "results": results,
            "count": len(results),
            "error": error,
            "sufficient": (not error) and len(results) > 0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
