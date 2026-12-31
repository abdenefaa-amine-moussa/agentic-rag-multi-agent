"""Pipeline Orchestrateur Multi-Agent LangGraph (Architecture 2).

Coordonne les trois agents spécialisés (`DocumentAgent`, `SQLAgent`, `WebAgent`) au sein
d'un StateGraph LangGraph incluant :
1. Garde-fou d'entrée (`guardrail`) : règles rapides (sécurité/mots-clés) + vérification de périmètre LLM
2. Orchestrateur LLM (`orchestrator`) : sélection dynamique des agents + sous-requêtes (ou refus hors périmètre)
3. Exécution des agents (`execute_agents`) : délégation aux 3 agents spécialisés
4. Reflection & Reformulation (`reflection`) : détection de résultats insuffisants et boucle bornée
5. Synthèse & Vérification (`synthesize`) : combinaison multi-sources, citations et garde-fou de sortie
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

import config
from .doc_agent import DocumentAgent
from .guardrails import check_input_guardrail, check_output_guardrail
from .sql_agent import SQLAgent
from .state import AgentState
from .web_agent import WebAgent

OFF_TOPIC_MESSAGE = (
    "Demande hors périmètre : cet assistant est dédié à l'ingénierie logicielle "
    "(Git, Python, Kubernetes, DevOps), au suivi interne DevOps (équipes, services, incidents SQL) "
    "et à la veille technique Web."
)


class AgenticRagPipeline:
    """Orchestrateur Multi-Agent LangGraph combinant Documents, SQL et Web."""

    def __init__(
        self,
        llm=None,
        doc_agent: DocumentAgent | None = None,
        sql_agent: SQLAgent | None = None,
        web_agent: WebAgent | None = None,
        embedder=None,
        collection=None,
        use_mcp: bool = config.USE_MCP,
        use_llm_guardrail: bool | None = None,
    ):
        self.llm = llm or self._build_default_llm()
        self.doc_agent = doc_agent or DocumentAgent(
            embedder=embedder, collection=collection, use_mcp=use_mcp
        )
        self.sql_agent = sql_agent or SQLAgent(llm=self.llm, use_mcp=use_mcp)
        self.web_agent = web_agent or WebAgent()
        self.use_llm_guardrail = (
            getattr(config, "USE_LLM_GUARDRAIL", True)
            if use_llm_guardrail is None
            else use_llm_guardrail
        )
        self.memory = MemorySaver()
        self.graph = self._build_graph()

    @staticmethod
    def _build_default_llm():
        if not config.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY manquante : copiez `.env.example` en `.env` et renseignez votre clé Groq."
            )
        return ChatGroq(
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

    def _invoke_llm(self, messages: list, metrics: dict[str, Any]) -> str:
        resp = self.llm.invoke(messages)
        usage = getattr(resp, "usage_metadata", None) or {}
        metrics["input_tokens"] = metrics.get("input_tokens", 0) + int(usage.get("input_tokens", 0))
        metrics["output_tokens"] = metrics.get("output_tokens", 0) + int(usage.get("output_tokens", 0))
        metrics["llm_calls"] = metrics.get("llm_calls", 0) + 1
        return (getattr(resp, "content", str(resp)) or "").strip()

    @staticmethod
    def _parse_json(raw: str, fallback: dict[str, Any]) -> dict[str, Any]:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return fallback
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return fallback

    # ------------------------------------------------------------------ #
    # Nœud 1 : Garde-fou d'entrée (règles rapides + vérification LLM)
    # ------------------------------------------------------------------ #
    def _node_guardrail(self, state: AgentState) -> AgentState:
        ok, reason = check_input_guardrail(state["question"])
        traces = list(state.get("traces", []))
        if not ok:
            traces.append({
                "step": "guardrail",
                "status": "blocked",
                "method": "rules",
                "observation": reason,
            })
            return {
                "blocked": True,
                "block_reason": reason,
                "final_answer": reason,
                "sources": [],
                "traces": traces,
            }

        if self.use_llm_guardrail:
            history_lines = [
                f"- {m['role']}: {m['content'][:300]}"
                for m in state.get("chat_history", [])[-4:]
            ]
            history_block = "\n".join(history_lines) if history_lines else "Aucun historique."

            scope_sys_prompt = (
                "Tu es un classifieur de périmètre strict pour un assistant d'ingénierie logicielle et DevOps.\n"
                "Détermine si la question actuelle (en tenant compte de l'historique éventuel) relève du périmètre autorisé :\n"
                "- Ingénierie logicielle : Git, Python, Kubernetes, Docker, CI/CD, Linux, réseaux, bases de données, programmation.\n"
                "- Base interne DevOps : équipes, responsables, budgets, microservices, déploiements, namespaces K8s, incidents P1/P2/P3.\n"
                "- Veille technique IT : dernières versions d'outils/langages logiciels, sécurité informatique, bonnes pratiques DevOps.\n"
                "- Questions de suivi courtes rattachées à un échange précédent dans ce périmètre (ex. 'et son équipe ?', 'explique mieux').\n\n"
                "Tout autre sujet (sport, récompenses sportives comme le Ballon d'Or, célébrités, cuisine, médecine, politique, "
                "finance personnelle, actualité générale non IT) est HORS PÉRIMÈTRE.\n\n"
                "Réponds UNIQUEMENT par OUI (dans le périmètre) ou NON (hors périmètre)."
            )
            scope_user_prompt = (
                f"Historique récent :\n{history_block}\n\n"
                f"Question actuelle : {state['question']}"
            )
            decision = self._invoke_llm(
                [SystemMessage(content=scope_sys_prompt), HumanMessage(content=scope_user_prompt)],
                state["metrics"],
            )
            is_off_topic = bool(re.match(r"^\s*[*_`]*\s*(NON|NO)\b", decision.upper()))
            if is_off_topic:
                traces.append({
                    "step": "guardrail",
                    "status": "blocked",
                    "method": "llm_scope",
                    "decision": decision,
                    "observation": OFF_TOPIC_MESSAGE,
                })
                return {
                    "blocked": True,
                    "block_reason": OFF_TOPIC_MESSAGE,
                    "final_answer": OFF_TOPIC_MESSAGE,
                    "sources": [],
                    "traces": traces,
                }
            traces.append({
                "step": "guardrail",
                "status": "passed",
                "method": "llm_scope",
                "decision": decision,
                "observation": "Question validée (sécurité et périmètre OK).",
            })
        else:
            traces.append({
                "step": "guardrail",
                "status": "passed",
                "method": "rules",
                "observation": "Question validée (sécurité et périmètre OK).",
            })

        return {"blocked": False, "block_reason": "", "traces": traces}

    # ------------------------------------------------------------------ #
    # Nœud 2 : Orchestrateur (sélection dynamique + décomposition)
    # ------------------------------------------------------------------ #
    def _node_orchestrator(self, state: AgentState) -> AgentState:
        allowed = state.get("allowed_agents") or ["doc", "sql", "web"]
        history_lines = [
            f"- {m['role']}: {m['content']}" for m in state.get("chat_history", [])[-6:]
        ]
        history_block = "\n".join(history_lines) if history_lines else "Aucun historique."

        sys_prompt = f"""Tu es l'orchestrateur d'un système Agentic RAG Multi-Sources dédié à l'ingénierie logicielle et au DevOps.
Ton rôle : analyser la question (en tenant compte de l'historique conversationnel pour résoudre les pronoms comme "cette équipe", "ce service", etc.) et sélectionner UNIQUEMENT les agents pertinents parmi : {allowed}.

Description des agents spécialisés :
- "doc" : corpus documentaire technique interne (Pro Git : états de fichiers, staging, .gitignore, git commit -a ; Tutoriel Python : modules, sys.path, exceptions/try-except ; Kubernetes : Pods, multi-conteneurs, sidecars, probes).
- "sql" : base de données relationnelle interne DevOps (`teams`, `services`, `incidents` : équipes, responsables, budgets, microservices, versions Python déployées, namespaces K8s, réplicas, incidents P1/P2/P3, statuts, durées, causes racines). La sous-requête `"sql"` doit être formulée en langage naturel, sans écrire de SQL.
- "web" : recherche Web externe UNIQUEMENT pour la veille technique en ingénierie logicielle et DevOps (dernières versions stables de Python/Kubernetes/Git, outils externes comme GitHub Actions, bonnes pratiques techniques récentes). Jamais pour du sport, de la culture générale ou de l'actualité non technique.

Si la question est manifestement hors du périmètre ingénierie logicielle / DevOps, renvoie `"agents": []` avec la raison.

Réponds STRICTEMENT avec un objet JSON valide :
{{
  "agents": ["doc", "sql"],
  "subqueries": {{
    "doc": "sous-requête ciblée pour la documentation",
    "sql": "sous-requête claire et autonome en langage naturel pour l'agent SQL"
  }},
  "rationale": "Justification concise du routage"
}}"""

        user_prompt = f"Historique conversationnel :\n{history_block}\n\nQuestion actuelle : {state['question']}"
        raw = self._invoke_llm(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)],
            state["metrics"],
        )

        fallback_agent = allowed[0] if allowed else "doc"
        plan = self._parse_json(
            raw,
            {
                "agents": [fallback_agent],
                "subqueries": {fallback_agent: state["question"]},
                "rationale": "Routage par défaut (JSON non structuré).",
            },
        )

        raw_agents = plan.get("agents")
        traces = list(state.get("traces", []))
        if isinstance(raw_agents, list) and len(raw_agents) == 0:
            reason = plan.get("rationale") or OFF_TOPIC_MESSAGE
            traces.append({
                "step": "orchestrator",
                "selected_agents": [],
                "status": "blocked",
                "rationale": reason,
            })
            return {
                "selected_agents": [],
                "blocked": True,
                "block_reason": reason,
                "final_answer": OFF_TOPIC_MESSAGE,
                "sources": [],
                "traces": traces,
            }

        agents = [a for a in (raw_agents or []) if a in allowed]
        if not agents:
            agents = [fallback_agent]

        subqueries = dict(plan.get("subqueries") or {})
        for a in agents:
            subqueries.setdefault(a, state["question"])

        traces.append({
            "step": "orchestrator",
            "selected_agents": agents,
            "subqueries": {a: subqueries[a] for a in agents},
            "rationale": plan.get("rationale", ""),
        })

        return {
            "selected_agents": agents,
            "subqueries": subqueries,
            "routing_rationale": plan.get("rationale", ""),
            "retry_agents": agents,
            "iteration": 0,
            "traces": traces,
        }

    # ------------------------------------------------------------------ #
    # Nœud 3 : Délégation aux agents spécialisés
    # ------------------------------------------------------------------ #
    def _node_execute_agents(self, state: AgentState) -> AgentState:
        to_run = state.get("retry_agents") or state.get("selected_agents", [])
        subq = state.get("subqueries", {})
        traces = list(state.get("traces", []))
        iteration = state.get("iteration", 0) + 1
        updates: dict[str, Any] = {"iteration": iteration}

        if "doc" in to_run:
            res = self.doc_agent.run(subq.get("doc", state["question"]))
            updates["doc_result"] = res
            traces.append({
                "step": "doc_agent",
                "iteration": iteration,
                "query": res["query"],
                "chunks_found": len(res["chunks"]),
                "best_score": res["best_score"],
                "sufficient": res["sufficient"],
                "via_mcp": res["via_mcp"],
                "error": res.get("error", ""),
            })

        if "sql" in to_run:
            res = self.sql_agent.run(subq.get("sql", state["question"]), metrics=state["metrics"])
            updates["sql_result"] = res
            traces.append({
                "step": "sql_agent",
                "iteration": iteration,
                "query": res["query"],
                "sql": res["sql"],
                "row_count": res["row_count"],
                "sufficient": res["sufficient"],
                "via_mcp": res.get("via_mcp", False),
                "error": res.get("error", ""),
            })

        if "web" in to_run:
            res = self.web_agent.run(subq.get("web", state["question"]))
            updates["web_result"] = res
            traces.append({
                "step": "web_agent",
                "iteration": iteration,
                "query": res["query"],
                "results_count": res["count"],
                "sufficient": res["sufficient"],
                "provider": res.get("provider", ""),
                "error": res.get("error", ""),
            })

        updates["traces"] = traces
        return updates

    # ------------------------------------------------------------------ #
    # Nœud 4 : Reflection & Reformulation (boucle bornée par max_iterations)
    # ------------------------------------------------------------------ #
    def _node_reflection(self, state: AgentState) -> AgentState:
        iteration = state.get("iteration", 1)
        max_iter = state.get("max_iterations", config.MAX_ITERATIONS)
        traces = list(state.get("traces", []))

        weak_agents: list[str] = []
        diagnostics: list[str] = []
        for a in state.get("selected_agents", []):
            res = state.get(f"{a}_result")
            if res and not res.get("sufficient", False):
                weak_agents.append(a)
                diagnostics.append(
                    f"{a}: error='{res.get('error', '')}', "
                    f"best_score={res.get('best_score', 'N/A')}, "
                    f"rows={res.get('row_count', res.get('count', 'N/A'))}"
                )

        if not weak_agents or iteration >= max_iter:
            note = (
                "Tous les agents ont retourné des résultats suffisants."
                if not weak_agents
                else f"Limite d'itérations atteinte ({iteration}/{max_iter}) ; passage à la synthèse."
            )
            traces.append({
                "step": "reflection",
                "iteration": iteration,
                "decision": "synthesize",
                "weak_agents": weak_agents,
                "note": note,
            })
            return {
                "needs_retry": False,
                "retry_agents": [],
                "reflection_notes": note,
                "traces": traces,
            }

        # Reformulation ciblée par le LLM pour les agents insuffisants
        sys_prompt = """Tu es le module de Reflection d'un système Agentic RAG.
Certains agents ont retourné des résultats vides, faibles ou en erreur.
Reformule une sous-requête plus précise et mieux adaptée pour chaque agent en difficulté :
- Pour "doc" : utilise des termes techniques précis (anglais/français, ex: "Pod multiple containers sidecar", "sys.path PYTHONPATH", ".gitignore git commit -a").
- Pour "sql" : reformule l'intention métier clairement par rapport aux tables teams, services, incidents.
- Pour "web" : formule des mots-clés concis orientés moteur de recherche.

Réponds STRICTEMENT en JSON :
{"subqueries": {"agent": "nouvelle sous-requête"}, "reason": "explication courte"}"""

        user_prompt = (
            f"Question initiale : {state['question']}\n"
            f"Agents à relancer : {weak_agents}\n"
            f"Diagnostics : {'; '.join(diagnostics)}\n"
            f"Sous-requêtes précédentes : {json.dumps(state.get('subqueries', {}), ensure_ascii=False)}"
        )
        raw = self._invoke_llm(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)],
            state["metrics"],
        )
        parsed = self._parse_json(raw, {"subqueries": {}, "reason": "Reformulation automatique."})

        new_subq = dict(state.get("subqueries", {}))
        for a in weak_agents:
            candidate = (parsed.get("subqueries") or {}).get(a)
            if candidate and isinstance(candidate, str) and candidate.strip():
                new_subq[a] = candidate.strip()

        traces.append({
            "step": "reflection",
            "iteration": iteration,
            "decision": "retry",
            "retry_agents": weak_agents,
            "reformulated_subqueries": {a: new_subq[a] for a in weak_agents},
            "note": parsed.get("reason", ""),
        })
        return {
            "needs_retry": True,
            "retry_agents": weak_agents,
            "subqueries": new_subq,
            "reflection_notes": parsed.get("reason", ""),
            "traces": traces,
        }

    # ------------------------------------------------------------------ #
    # Nœud 5 : Synthèse multi-sources, citations et garde-fou de sortie
    # ------------------------------------------------------------------ #
    def _node_synthesize(self, state: AgentState) -> AgentState:
        sections: list[str] = []
        sources: list[dict[str, Any]] = []

        doc_res = state.get("doc_result")
        if doc_res and doc_res.get("chunks"):
            lines = []
            for c in doc_res["chunks"]:
                loc = c["source"] + (f", p.{c['page']}" if c.get("page") else "")
                lines.append(f"[DOC-{c['rank']}] ({loc}, score={c['score']}) :\n{c['text']}")
                sources.append({
                    "type": "Document",
                    "tag": f"DOC-{c['rank']}",
                    "ref": loc,
                    "title": c.get("title", ""),
                    "score": c["score"],
                })
            sections.append("### Source 1 : Documentation interne (Agent Documents)\n" + "\n\n".join(lines))

        sql_res = state.get("sql_result")
        if sql_res:
            sql_block = (
                f"Requête SQL exécutée : `{sql_res.get('sql', '')}`\n"
                f"Nombre de lignes : {sql_res.get('row_count', 0)}\n"
                f"Erreur : {sql_res.get('error') or 'Aucune'}\n"
                f"Données : {json.dumps(sql_res.get('rows', []), ensure_ascii=False)}"
            )
            sections.append("### Source 2 : Base de données DevOps (Agent SQL)\n" + sql_block)
            if sql_res.get("rows"):
                sources.append({
                    "type": "SQL",
                    "tag": "SQL",
                    "ref": sql_res.get("sql", ""),
                    "rows": sql_res.get("row_count", 0),
                })

        web_res = state.get("web_result")
        if web_res and web_res.get("results"):
            lines = []
            for i, r in enumerate(web_res["results"], start=1):
                lines.append(f"[WEB-{i}] {r['title']} ({r['url']}) :\n{r['snippet']}")
                sources.append({
                    "type": "Web",
                    "tag": f"WEB-{i}",
                    "ref": r["title"],
                    "url": r["url"],
                })
            sections.append("### Source 3 : Recherche Web externe (Agent Web)\n" + "\n\n".join(lines))

        context_str = "\n\n".join(sections) if sections else "Aucune donnée pertinente n'a été trouvée."

        sys_prompt = """Tu es l'agent de synthèse final d'un assistant Agentic RAG multi-sources.
Règles strictes :
1. Réponds dans la langue de la question, de manière claire, structurée et rigoureuse.
2. Appuie-toi UNIQUEMENT sur les résultats fournis par les agents ci-dessous ; n'invente jamais de chiffres, de services ou de faits absents.
3. Cite explicitement tes sources dans le texte : [DOC-1], [SQL], [WEB-1]...
4. Si plusieurs sources ont été interrogées, combine leurs informations de façon cohérente.
5. Si les sources disponibles ne contiennent pas l'information demandée, indique-le clairement sans halluciner."""

        user_prompt = f"{context_str}\n\nQuestion utilisateur : {state['question']}"
        raw_answer = self._invoke_llm(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)],
            state["metrics"],
        )
        final_answer = check_output_guardrail(raw_answer)

        traces = list(state.get("traces", []))
        traces.append({
            "step": "synthesizer",
            "sources_used": len(sources),
            "answer_chars": len(final_answer),
        })

        return {
            "final_answer": final_answer,
            "sources": sources,
            "traces": traces,
        }

    # ------------------------------------------------------------------ #
    # Construction du graphe LangGraph
    # ------------------------------------------------------------------ #
    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("guardrail", self._node_guardrail)
        builder.add_node("orchestrator", self._node_orchestrator)
        builder.add_node("execute_agents", self._node_execute_agents)
        builder.add_node("reflection", self._node_reflection)
        builder.add_node("synthesize", self._node_synthesize)

        builder.add_edge(START, "guardrail")
        builder.add_conditional_edges(
            "guardrail",
            lambda s: END if s.get("blocked") else "orchestrator",
        )
        builder.add_conditional_edges(
            "orchestrator",
            lambda s: END if s.get("blocked") else "execute_agents",
        )
        builder.add_edge("execute_agents", "reflection")
        builder.add_conditional_edges(
            "reflection",
            lambda s: "execute_agents" if s.get("needs_retry") else "synthesize",
        )
        builder.add_edge("synthesize", END)
        return builder.compile(checkpointer=self.memory)

    def ask(
        self,
        question: str,
        thread_id: str = "default",
        chat_history: list[dict[str, str]] | None = None,
        allowed_agents: list[str] | None = None,
        max_iterations: int = config.MAX_ITERATIONS,
    ) -> dict[str, Any]:
        """Point d'entrée principal : exécute le graphe Multi-Agent et retourne état + métriques."""
        t0 = time.perf_counter()
        metrics: dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "llm_calls": 0,
            "latency_s": 0.0,
        }
        initial_state: AgentState = {
            "question": question,
            "chat_history": chat_history or [],
            "allowed_agents": allowed_agents or ["doc", "sql", "web"],
            "max_iterations": max_iterations,
            "traces": [],
            "metrics": metrics,
        }
        result = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id}},
        )
        metrics["latency_s"] = round(time.perf_counter() - t0, 3)
        metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
        result["metrics"] = metrics
        return result