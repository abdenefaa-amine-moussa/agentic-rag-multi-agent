"""Analyse comparative des performances : RAG Classique (Avant) vs Agentic RAG (Après).

Conforme à la section 6 du cahier des charges :
- Comparaison à sources identiques (bloc `doc_only`)
- Évaluation de la valeur ajoutée des sources SQL et Web (`sql_only`, `web_only`, `multi_*`)
- Mesure de la latence moyenne, des tokens (entrée/sortie), du nombre d'appels LLM et de la couverture
- Génération de tableaux (`results/comparison_summary.md`, `results/comparison_results.csv`)
  et de graphiques comparatifs (`results/charts/comparison_metrics.png`).

Usage :
    python scripts/evaluate_comparison.py
"""
import _bootstrap  # noqa: F401
import json
import time

import matplotlib.pyplot as plt
import pandas as pd

import config
from database.init_db import init_database
from src.agentic_rag.pipeline import AgenticRagPipeline
from src.rag import pipeline as naive_pipeline
from src.rag import step4_embeddings, step5_indexing, step7_augmentation


def keyword_score(answer: str, keywords: list[str]) -> float:
    """Score automatique simple (0 à 1) basé sur la présence des mots-clés attendus."""
    if not keywords:
        return 1.0
    low = (answer or "").lower()
    hits = sum(1 for kw in keywords if kw.lower() in low)
    return round(hits / len(keywords), 3)


def run_naive_with_metrics(question: str, embedder, collection) -> dict:
    """Exécute le RAG naïf en capturant latence et tokens Groq réels."""
    from groq import Groq

    t0 = time.perf_counter()
    retrieved = naive_pipeline.step6_retrieval.retrieve(question, embedder, collection, config.TOP_K)
    messages = step7_augmentation.build_prompt(question, retrieved)

    client = Groq(api_key=config.GROQ_API_KEY)
    kwargs = {"extra_body": {"reasoning_effort": "low"}} if config.GROQ_MODEL.startswith("openai/gpt-oss") else {}
    completion = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=messages,
        temperature=config.LLM_TEMPERATURE,
        max_completion_tokens=config.LLM_MAX_TOKENS,
        **kwargs,
    )
    raw = (completion.choices[0].message.content or "").strip()
    refused = naive_pipeline.step8_generation.is_refusal(raw)
    answer = config.NO_ANSWER_MESSAGE if refused else raw
    usage = completion.usage

    return {
        "answer": answer,
        "refused": refused,
        "latency_s": round(time.perf_counter() - t0, 3),
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "llm_calls": 1,
    }


def generate_charts(df: pd.DataFrame) -> None:
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Comparaison RAG Classique vs Agentic RAG (Multi-Agent)", fontsize=14, fontweight="bold")

    blk = df.groupby("block")[["naive_score", "agentic_score"]].mean()
    blk.plot(kind="bar", ax=axes[0, 0], color=["#6c8ebf", "#2e7d32"])
    axes[0, 0].set_title("Score moyen de couverture par catégorie")
    axes[0, 0].set_ylabel("Score (0 à 1)")
    axes[0, 0].set_ylim(0, 1.1)
    axes[0, 0].tick_params(axis="x", rotation=25)
    axes[0, 0].legend(["RAG Classique", "Agentic RAG"])

    lat = pd.Series(
        [df["naive_latency_s"].mean(), df["agentic_latency_s"].mean()],
        index=["RAG Classique", "Agentic RAG"],
    )
    lat.plot(kind="bar", ax=axes[0, 1], color=["#6c8ebf", "#e67e22"])
    axes[0, 1].set_title("Temps d'exécution moyen par question (s)")
    axes[0, 1].set_ylabel("Secondes")
    axes[0, 1].tick_params(axis="x", rotation=0)

    tok = pd.DataFrame(
        {
            "Entrée": [df["naive_in_tok"].mean(), df["agentic_in_tok"].mean()],
            "Sortie": [df["naive_out_tok"].mean(), df["agentic_out_tok"].mean()],
        },
        index=["RAG Classique", "Agentic RAG"],
    )
    tok.plot(kind="bar", stacked=True, ax=axes[1, 0], color=["#5c6bc0", "#26a69a"])
    axes[1, 0].set_title("Consommation moyenne de tokens / question")
    axes[1, 0].set_ylabel("Tokens")
    axes[1, 0].tick_params(axis="x", rotation=0)

    calls = pd.Series(
        [df["naive_calls"].mean(), df["agentic_calls"].mean()],
        index=["RAG Classique", "Agentic RAG"],
    )
    calls.plot(kind="bar", ax=axes[1, 1], color=["#6c8ebf", "#8e44ad"])
    axes[1, 1].set_title("Nombre moyen d'appels LLM / question")
    axes[1, 1].set_ylabel("Appels LLM")
    axes[1, 1].tick_params(axis="x", rotation=0)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = config.CHARTS_DIR / "comparison_metrics.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Graphique enregistré : {out_path}")


def main() -> None:
    if not config.SQL_DB_PATH.exists():
        init_database()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    questions = json.loads(config.EVAL_BENCHMARK_PATH.read_text(encoding="utf-8"))

    embedder = step4_embeddings.Embedder()
    collection = step5_indexing.open_collection()
    agentic = AgenticRagPipeline(embedder=embedder, collection=collection)

    records = []
    for item in questions:
        qid = item["id"]
        print(f"[{qid}] ({item['block']}) {item['question'][:75]}...")

        n_res = run_naive_with_metrics(item["question"], embedder, collection)
        allowed = ["doc"] if item["block"] == "doc_only" else ["doc", "sql", "web"]
        a_res = agentic.ask(item["question"], thread_id=f"eval_{qid}", allowed_agents=allowed)
        a_met = a_res["metrics"]

        records.append({
            "id": qid,
            "block": item["block"],
            "question": item["question"],
            "expected_agents": ",".join(item["expected_agents"]),
            "actual_agents": ",".join(a_res.get("selected_agents", [])),
            "naive_score": keyword_score(n_res["answer"], item["expected_keywords"]),
            "agentic_score": keyword_score(a_res.get("final_answer", ""), item["expected_keywords"]),
            "naive_refused": n_res["refused"],
            "agentic_blocked": bool(a_res.get("blocked", False)),
            "naive_latency_s": n_res["latency_s"],
            "agentic_latency_s": a_met["latency_s"],
            "naive_in_tok": n_res["input_tokens"],
            "naive_out_tok": n_res["output_tokens"],
            "naive_total_tok": n_res["total_tokens"],
            "agentic_in_tok": a_met["input_tokens"],
            "agentic_out_tok": a_met["output_tokens"],
            "agentic_total_tok": a_met["total_tokens"],
            "naive_calls": n_res["llm_calls"],
            "agentic_calls": a_met["llm_calls"],
        })

    df = pd.DataFrame(records)
    csv_path = config.RESULTS_DIR / "comparison_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    summary_lines = [
        "# Analyse comparative : RAG Classique vs Agentic RAG (Multi-Agent)\n",
        "## 1. Synthèse globale\n",
        f"- **Score moyen (couverture mots-clés)** : RAG Classique = `{df['naive_score'].mean():.3f}` | Agentic RAG = `{df['agentic_score'].mean():.3f}`",
        f"- **Latence moyenne / question** : RAG Classique = `{df['naive_latency_s'].mean():.2f} s` | Agentic RAG = `{df['agentic_latency_s'].mean():.2f} s`",
        f"- **Tokens moyens / question** : RAG Classique = `{df['naive_total_tok'].mean():.0f}` | Agentic RAG = `{df['agentic_total_tok'].mean():.0f}`",
        f"- **Appels LLM moyens / question** : RAG Classique = `{df['naive_calls'].mean():.2f}` | Agentic RAG = `{df['agentic_calls'].mean():.2f}`\n",
        "## 2. Comparaison par catégorie (Sources identiques vs Valeur ajoutée SQL & Web)\n",
        df.groupby("block")[
            ["naive_score", "agentic_score", "naive_latency_s", "agentic_latency_s", "naive_total_tok", "agentic_total_tok"]
        ].mean().round(3).to_markdown(),
        "\n\n## 3. Détail par question\n",
        df[["id", "block", "actual_agents", "naive_score", "agentic_score", "naive_latency_s", "agentic_latency_s", "agentic_calls"]].to_markdown(index=False),
    ]
    md_path = config.RESULTS_DIR / "comparison_summary.md"
    md_path.write_text("\n".join(summary_lines), encoding="utf-8")

    generate_charts(df)
    print(f"\nExport terminé :\n- {csv_path}\n- {md_path}")


if __name__ == "__main__":
    main()
