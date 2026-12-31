# Assistant Agentic RAG Multi-Sources (Architecture 2 : Multi-Agent + MCP)

Évolution du projet **RAG Naïf** (corpus Git, Python, Kubernetes avec ChromaDB + `intfloat/multilingual-e5-small` + Groq) vers un système **Agentic RAG Multi-Sources** construit avec **LangChain** et **LangGraph**.

---

## 1. Architecture choisie : Multi-Agent (Architecture 2)

```text
                         ┌───────────────────────────┐
                         │  Question + Historique    │
                         └─────────────┬─────────────┘
                                       ▼
                         ┌───────────────────────────┐
                         │    Nœud 1 : Guardrail     │──(Bloqué : règles / LLM)────► FIN
                         └─────────────┬─────────────┘
                                       ▼
                         ┌───────────────────────────┐
                         │  Nœud 2 : Orchestrateur   │──(agents = [] / hors sujet)─► FIN
                         └─────────────┬─────────────┘
                                       ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │                  Nœud 3 : Exécution des agents                      │◄───┐
    │  ┌──────────────────┐  ┌──────────────────┐  ┌───────────────────┐  │    │
    │  │   doc_agent.py   │  │   sql_agent.py   │  │   web_agent.py    │  │    │
    │  │ ChromaDB (+MCP)  │  │ SQLite RO (+MCP) │  │ DuckDuckGo/Tavily │  │    │
    │  └──────────────────┘  └──────────────────┘  └───────────────────┘  │    │
    └──────────────────────────────────┬──────────────────────────────────┘    │
                                       ▼                                       │
                         ┌───────────────────────────┐                         │
                         │    Nœud 4 : Reflection    │──(Reformulation)────────┘
                         └─────────────┬─────────────┘   (iter < max)
                                       │ (OK ou limite atteinte)
                                       ▼
                         ┌───────────────────────────┐
                         │     Nœud 5 : Synthèse     │
                         │ (Citations + masquage)    │
                         └───────────────────────────┘
```

### Structure du projet et découpage modulaire

- **`src/agentic_rag/doc_agent.py`** : Agent 1 — réutilise le retriever ChromaDB du projet RAG précédent (`src/rag/step4_embeddings.py`, `step5_indexing.py`, `step6_retrieval.py`), avec appel optionnel via MCP.
- **`src/agentic_rag/sql_agent.py`** : Agent 2 — génération NL-to-SQL dynamique (jointures, filtres, agrégations), accès SQLite en lecture seule (`mode=ro`) avec validation stricte des requêtes et auto-correction en cas d'erreur SQL.
- **`src/agentic_rag/web_agent.py`** : Agent 3 — recherche Web temps réel (`ddgs` / DuckDuckGo par défaut, ou Tavily si `TAVILY_API_KEY` est renseignée) avec traçabilité des titres et URLs.
- **`src/agentic_rag/guardrails.py`** : Garde-fous déterministes — filtrage d'injections de prompt et mots-clés hors périmètre, validation SQL lecture seule par expressions régulières et liste de mots-clés interdits, masquage de clés API en sortie.
- **`src/agentic_rag/pipeline.py`** : Orchestrateur LangGraph coordonnant le garde-fou d'entrée (règles + classifieur de périmètre LLM), la sélection dynamique des agents (avec refus si `"agents": []`), la mémoire conversationnelle (`MemorySaver`), la boucle de **Reflection** bornée et la synthèse avec citations (`[DOC-1]`, `[SQL]`, `[WEB-1]`).
- **`src/agentic_rag/state.py`** : Définition de l'état partagé (`AgentState`) du graphe LangGraph.
- **`src/mcp_server/server.py` & `client.py`** *(Bonus +1 point)* : Serveur **FastMCP** (`mcp>=1.2.0,<2`, transport `stdio`) exposant `search_documents`, `query_devops_sql` et `get_sql_schema`.
- **`src/rag/`** : Pipeline RAG classique réutilisé pour l'ingestion et la comparaison Avant / Après.
- **`database/`** : Schéma SQL, jeu de données et script d'initialisation de la base SQLite.
- **`scripts/`** : Scripts de téléchargement du corpus, ingestion ChromaDB, CLI, test MCP et évaluation comparative.
- **`tests/`** : Tests unitaires et fonctionnels (`test_agentic_rag.py`, `test_pipeline.py`).
- **`results/`** : Résultats exportés du benchmark comparatif (`comparison_summary.md`, `comparison_results.csv`, `charts/comparison_metrics.png`).
- **`app.py` & `config.py`** : Interface Streamlit (mode Multi-Agent, comparaison Naïf vs Agentic, toggle MCP, traçabilité complète) et configuration centrale.

---

## 2. Sources de données

### Corpus documentaire (`data/corpus/` → ChromaDB)
Quatre documents techniques décrits dans `data/corpus/sources.json` (~38 pages, indexés en **158 chunks** de dimension **384** avec `intfloat/multilingual-e5-small` dans la collection `rag_dev_logiciel`, index `HNSW (cosine)`) :
- `progit_recording_changes.pdf` (Pro Git, chap. 2)
- `python_tutorial_errors.rst` (Tutoriel Python — Errors and Exceptions)
- `python_tutorial_modules.rst` (Tutoriel Python — Modules)
- `kubernetes_pods.md` (Documentation Kubernetes — Pods)

### Base de données relationnelle SQL (`database/` → `data/devops_projects.db`)
Trois tables liées par clés étrangères (`teams` → `services` → `incidents`), alignées sur le corpus technique :
- `database/schema_and_seed.sql` : schéma + jeu de données complet (4 équipes, 8 microservices, 10 incidents).
- `database/init_db.py` : crée et alimente `data/devops_projects.db`.

---

## 3. Installation et exécution

**Prérequis** : Python 3.12 (testé sous Windows PowerShell) et une clé API **Groq** (`GROQ_API_KEY`).

```bash
# 1. Créer et activer un environnement virtuel
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell : .venv\Scripts\Activate.ps1

# 2. Installer les dépendances
python -m pip install -r requirements.txt

# 3. Configurer les variables d'environnement
cp .env.example .env               # Windows PowerShell : Copy-Item .env.example .env
# Éditer .env et renseigner GROQ_API_KEY (ne jamais publier le fichier .env)

# 4. Télécharger le corpus complet et alimenter ChromaDB (obligatoire au 1er lancement)
python scripts/download_corpus.py
python scripts/run_ingestion.py

# 5. Créer ou réinitialiser la base SQLite (déjà fournie dans data/devops_projects.db)
python database/init_db.py

# 6. Lancer l'interface Streamlit (Agentic RAG + Comparaison Naïf vs Agentic)
streamlit run app.py
```

> **Note dépendances** : ce projet utilise `pymupdf` (extraction PDF), `langchain-text-splitters`, `ddgs` (recherche DuckDuckGo), `tabulate` (export Markdown pandas) et `mcp>=1.2.0,<2` (requis pour `FastMCP`).

> **Note configuration** : le modèle LLM par défaut (`config.GROQ_MODEL`) est `openai/gpt-oss-120b` et le modèle d'embeddings est `intfloat/multilingual-e5-small`. La recherche Web fonctionne sans clé via DuckDuckGo ; `TAVILY_API_KEY` est optionnelle. Le garde-fou de périmètre LLM est activé par défaut dans `pipeline.py` (désactivable en passant `use_llm_guardrail=False` ou via `USE_LLM_GUARDRAIL` si exposé dans `config.py`).

---

## 4. Commandes utiles

- **CLI Agentic RAG** :
  ```bash
  python scripts/ask_agentic_cli.py "Quels services sont en état Degraded ?"
  ```
- **CLI Agentic RAG avec serveur MCP (Bonus)** :
  ```bash
  python scripts/ask_agentic_cli.py "Quels services sont en état Degraded ?" --mcp
  ```
- **Tester le serveur MCP (découverte des outils, SELECT et blocage DROP)** :
  ```bash
  python scripts/test_mcp_server.py
  ```
- **Évaluation comparative Avant / Après (11 scénarios `B1`–`B11`, tableaux + graphiques dans `results/`)** :
  ```bash
  python scripts/evaluate_comparison.py
  ```
- **Tests unitaires & fonctionnels (27 tests avec la version à jour de `tests/test_agentic_rag.py`)** :
  ```bash
  pytest tests/ -v
  ```