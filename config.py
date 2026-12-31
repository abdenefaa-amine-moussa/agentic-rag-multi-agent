"""Configuration centrale du projet Agentic RAG Multi-Sources.

Aucun secret n'est stocké ici : les clés API sont lues depuis le fichier `.env`.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# --- Chemins -----------------------------------------------------------------
CORPUS_DIR = ROOT / "data" / "corpus"
MANIFEST_PATH = CORPUS_DIR / "sources.json"
CHROMA_DIR = ROOT / "data" / "chroma_db"
SQL_DB_PATH = ROOT / "data" / "devops_projects.db"
SQL_SCHEMA_PATH = ROOT / "database" / "schema_and_seed.sql"
RESULTS_DIR = ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
EVAL_QUESTIONS_PATH = ROOT / "data" / "eval_questions.json"
EVAL_BENCHMARK_PATH = ROOT / "data" / "eval_benchmark.json"
COLLECTION_NAME = "rag_dev_logiciel"

# --- Étape 2 : estimation de pages pour les formats non paginés (.rst, .md) ---
CHARS_PER_PAGE = 3000

# --- Étape 3 : chunking -------------------------------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
MIN_CHUNK_CHARS = 60

# --- Étape 4 : embeddings -----------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_DIM = 384
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# --- Étape 6 : retrieval ------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIMILARITY = None
# Seuil de pertinence utilisé par l'Agent Documents pour déclencher une reformulation
DOC_RELEVANCE_THRESHOLD = float(os.getenv("DOC_RELEVANCE_THRESHOLD", "0.75"))

# --- LLM (Groq via LangChain) ------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))

NO_ANSWER_TOKEN = "INFORMATION_INSUFFISANTE"
NO_ANSWER_MESSAGE = (
    "Je ne dispose pas d'informations suffisantes dans les sources disponibles "
    "pour répondre à cette question."
)

# --- Paramètres Agentic RAG (Architecture 2 : Multi-Agent) -------------------
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "2"))
MAX_SQL_ROWS = int(os.getenv("MAX_SQL_ROWS", "50"))
WEB_MAX_RESULTS = int(os.getenv("WEB_MAX_RESULTS", "5"))
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# --- Bonus MCP (Model Context Protocol) --------------------------------------
USE_MCP = os.getenv("USE_MCP", "false").lower() in ("1", "true", "yes")
MCP_SERVER_SCRIPT = ROOT / "src" / "mcp_server" / "server.py"
