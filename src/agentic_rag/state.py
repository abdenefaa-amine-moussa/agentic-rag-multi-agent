"""Définition de l'état partagé du graphe LangGraph (Architecture 2 : Multi-Agent)."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # Entrée et contexte conversationnel
    question: str
    chat_history: list[dict[str, str]]
    allowed_agents: list[str]  # optionnel : ex. ["doc"] pour l'évaluation à sources identiques

    # Garde-fous d'entrée
    blocked: bool
    block_reason: str

    # Planification par l'orchestrateur
    selected_agents: list[str]         # sous-ensemble de ["doc", "sql", "web"]
    subqueries: dict[str, str]         # {"doc": "...", "sql": "...", "web": "..."}
    routing_rationale: str

    # Observations retournées par les 3 agents spécialisés
    doc_result: dict[str, Any]
    sql_result: dict[str, Any]
    web_result: dict[str, Any]

    # Boucle de Reflection & Reformulation
    iteration: int
    max_iterations: int
    needs_retry: bool
    retry_agents: list[str]
    reflection_notes: str

    # Sortie finale, traçabilité et métriques
    final_answer: str
    sources: list[dict[str, Any]]
    traces: list[dict[str, Any]]
    metrics: dict[str, Any]
