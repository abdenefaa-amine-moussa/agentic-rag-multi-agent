"""Package Agentic RAG (Architecture 2 : Multi-Agent avec LangGraph).

Modules :
- state.py      : état partagé LangGraph (AgentState)
- guardrails.py : garde-fous entrée, SQL lecture seule, sortie
- doc_agent.py  : Agent 1 — Documents (ChromaDB + support MCP)
- sql_agent.py  : Agent 2 — SQL (NL-to-SQL dynamique en lecture seule + support MCP)
- web_agent.py  : Agent 3 — Web (DuckDuckGo / Tavily avec traçabilité URL)
- pipeline.py   : Orchestrateur LangGraph (Routage -> Agents -> Reflection -> Synthèse)
"""
