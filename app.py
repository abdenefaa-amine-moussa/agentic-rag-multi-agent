"""Interface Streamlit — Assistant Agentic RAG Multi-Sources (Architecture 2 : Multi-Agent).

Lancement :
    streamlit run app.py

Fonctionnalités :
- Mode Agentic RAG Multi-Agent (Orchestrateur + Agent Documents + Agent SQL + Agent Web + Reflection)
- Mode Comparaison côte à côte : RAG Naïf vs Agentic RAG
- Activation optionnelle du serveur MCP (Bonus +1 point)
- Mémoire conversationnelle multi-tours (thread_id)
- Traçabilité complète : routage, sous-requêtes, requête SQL générée, chunks, URLs Web, métriques tokens/latence
- Inspection du corpus documentaire et de la base relationnelle SQLite
"""
from __future__ import annotations

import sqlite3
import time
import uuid

import pandas as pd
import streamlit as st

import config
from database.init_db import init_database
from src.agentic_rag.pipeline import AgenticRagPipeline
from src.rag import pipeline as naive_pipeline
from src.rag import step1_loading, step4_embeddings, step5_indexing

st.set_page_config(
    page_title="Agentic RAG Multi-Sources (Multi-Agent)",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def get_embedder():
    return step4_embeddings.Embedder()


def get_collection():
    try:
        col = step5_indexing.open_collection()
        return col if col.count() > 0 else None
    except Exception:
        return None


def ensure_sql_db():
    if not config.SQL_DB_PATH.exists():
        init_database()


def get_agentic_pipeline(use_mcp: bool) -> AgenticRagPipeline:
    key = f"agentic_pipeline_{use_mcp}"
    if key not in st.session_state:
        st.session_state[key] = AgenticRagPipeline(
            embedder=get_embedder(),
            collection=get_collection(),
            use_mcp=use_mcp,
        )
    return st.session_state[key]


def render_agentic_details(res: dict) -> None:
    metrics = res.get("metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Agents utilisés", ", ".join(res.get("selected_agents", [])) or "Bloqué")
    c2.metric("Latence", f"{metrics.get('latency_s', 0):.2f} s")
    c3.metric("Tokens totaux", f"{metrics.get('total_tokens', 0)}")
    c4.metric("Appels LLM", f"{metrics.get('llm_calls', 0)}")

    sources = res.get("sources", [])
    if sources:
        st.markdown("**Sources consultées**")
        for s in sources:
            if s["type"] == "Document":
                st.markdown(f"- `[{s['tag']}]` **Document** : `{s['ref']}` (score `{s['score']:.3f}`) — {s.get('title', '')}")
            elif s["type"] == "SQL":
                st.markdown(f"- `[SQL]` **Base DevOps** ({s.get('rows', 0)} lignes) : `{s['ref']}`")
            elif s["type"] == "Web":
                st.markdown(f"- `[{s['tag']}]` **Web** : [{s['ref']}]({s['url']})")

    with st.expander("🔍 Traçabilité complète (Actions, Observations, Reflection)"):
        if res.get("routing_rationale"):
            st.info(f"**Justification du routage :** {res['routing_rationale']}")
        sql_res = res.get("sql_result")
        if sql_res and sql_res.get("sql"):
            st.markdown("**Requête SQL générée (lecture seule) :**")
            st.code(sql_res["sql"], language="sql")
            if sql_res.get("rows"):
                st.dataframe(pd.DataFrame(sql_res["rows"]), use_container_width=True)
            elif sql_res.get("error"):
                st.error(sql_res["error"])
        st.markdown("**Journal d'exécution étape par étape :**")
        st.json(res.get("traces", []))


# --------------------------------- Initialisation session ---------------------------------
st.session_state.setdefault("thread_id", str(uuid.uuid4()))
st.session_state.setdefault("messages", [])
ensure_sql_db()

# --------------------------------- Barre latérale ---------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    mode = st.radio(
        "Mode d'exécution",
        ["Agentic RAG (Multi-Agent)", "Comparaison : Naïf vs Agentic"],
        index=0,
    )
    use_mcp = st.toggle("Activer le serveur MCP ", value=config.USE_MCP)
    max_iter = st.slider("Limite d'itérations (Reflection)", 1, 3, config.MAX_ITERATIONS)
    st.caption(f"LLM : Groq / `{config.GROQ_MODEL}`")
    st.caption(f"Embeddings : `{config.EMBEDDING_MODEL}`")

    col_a, col_b = st.columns(2)
    if col_a.button("🗑️ Effacer chat", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.rerun()
    if col_b.button("🔄 Réinit. SQL", use_container_width=True):
        init_database()
        st.success("Base SQL réinitialisée.")

    if st.button("📚 Reconstruire l'index ChromaDB", use_container_width=True):
        with st.spinner("Indexation du corpus..."):
            report = naive_pipeline.ingest(embedder=get_embedder())
        st.success(f"{report.stats['vectors']} vecteurs indexés.")

    st.divider()
    st.subheader("Sources actives")
    st.markdown("- **Documents** : Git, Python, Kubernetes (ChromaDB)")
    st.markdown("- **SQL** : `devops_projects.db` (`teams`, `services`, `incidents`)")
    st.markdown("- **Web** : Recherche temps réel (DuckDuckGo / Tavily)")

    with st.expander("📄 Corpus documentaire"):
        for doc in step1_loading.load_documents():
            st.markdown(f"- **{doc.filename}** ({doc.n_pages} p.)")

    with st.expander("🗄️ Aperçu base SQL"):
        uri = f"file:{config.SQL_DB_PATH.resolve()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            for tbl in ("teams", "services", "incidents"):
                n = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                st.markdown(f"- `{tbl}` : **{n}** lignes")

# ------------------------------------ Zone principale ------------------------------------
st.title("🤖 Assistant Agentic RAG Multi-Sources")
st.caption(
    "Architecture 2 (Multi-Agent LangGraph) : Orchestrateur + Agent Documents + Agent SQL + Agent Web + Reflection & Guardrails."
)

collection = get_collection()
if collection is None:
    st.warning("Index ChromaDB manquant. Cliquez sur « Reconstruire l'index ChromaDB » dans la barre latérale.")

for item in st.session_state["messages"]:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        if item["mode"] == "Comparaison : Naïf vs Agentic":
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📚 RAG Naïf (Documents seuls)")
                st.write(item["naive"]["answer"])
                st.caption(f"Latence : {item['naive']['latency_s']:.2f} s | Refus : {item['naive']['refused']}")
            with col2:
                st.subheader("🤖 Agentic RAG (Multi-Agent)")
                st.write(item["agentic"]["final_answer"])
                render_agentic_details(item["agentic"])
        else:
            if item["agentic"].get("blocked"):
                st.warning(item["agentic"]["final_answer"])
            else:
                st.write(item["agentic"]["final_answer"])
            render_agentic_details(item["agentic"])

question = st.chat_input(
    "Posez une question (Docs Git/Python/K8s, SQL DevOps, Web, ou combinaison)...",
    disabled=collection is None,
)

if question:
    chat_history = []
    for prev in st.session_state["messages"][-4:]:
        chat_history.append({"role": "user", "content": prev["question"]})
        chat_history.append({"role": "assistant", "content": prev["agentic"].get("final_answer", "")})

    try:
        agentic_pipe = get_agentic_pipeline(use_mcp=use_mcp)
        with st.spinner("Orchestration Multi-Agent en cours..."):
            agentic_res = agentic_pipe.ask(
                question=question,
                thread_id=st.session_state["thread_id"],
                chat_history=chat_history,
                max_iterations=max_iter,
            )

        naive_res = None
        if mode == "Comparaison : Naïf vs Agentic":
            with st.spinner("Exécution du RAG Naïf pour comparaison..."):
                t0 = time.perf_counter()
                nr = naive_pipeline.ask(question, get_embedder(), collection, config.TOP_K)
                naive_res = {
                    "answer": nr.answer,
                    "refused": nr.refused,
                    "latency_s": round(time.perf_counter() - t0, 3),
                }

        st.session_state["messages"].append({
            "mode": mode,
            "question": question,
            "agentic": agentic_res,
            "naive": naive_res,
        })
        st.rerun()
    except Exception as exc:
        st.error(f"Erreur d'exécution : {exc}")
