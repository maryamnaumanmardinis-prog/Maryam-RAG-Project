"""Central settings. Every other module imports from here."""
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------- Paths (built from this file's location, so they work anywhere) ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

LISTINGS_CSV = RAW_DIR / "listings" / "houses.csv"
LEASES_DIR = RAW_DIR / "leases"
FAQ_DIR = RAW_DIR / "faq"

# ---------- Secrets (read from .env) ----------
load_dotenv(PROJECT_ROOT / ".env")

# ---------- Chosen by the evaluation (tests/evaluate.py) ----------
HYBRID_ALPHA = 0.75          # best MRR on the 20 tune questions
AGENT_USE_RERANK = False     # False = Stage 3 inside the chatbot, True = Stage 4


def _require(name: str) -> str:
    """Return an environment variable, or fail with a clear message."""
    value = os.getenv(name)
    if not value or not value.strip():
        raise RuntimeError(f"Missing environment variable: {name}. Check your .env file.")
    return value.strip()  # strip() guards against stray spaces


WEAVIATE_URL = _require("WEAVIATE_URL")
WEAVIATE_API_KEY = _require("WEAVIATE_API_KEY")
COHERE_API_KEY = _require("COHERE_API_KEY")

# ---------- Weaviate collection names (must start with a capital letter) ----------
LISTINGS_COLLECTION = "Listings"
LEASES_COLLECTION = "Leases"
FAQ_COLLECTION = "FAQ"

# ---------- Cohere models ----------
EMBED_MODEL = "embed-v5.0-pro"       # fixed per collection once created
RERANK_MODEL = "rerank-v5.0-fast"
CHAT_MODEL = "command-a-plus-05-2026"

# ---------- Ingestion settings ----------
LISTINGS_SAMPLE_SIZE = 150  # set to None later to ingest all rows
RANDOM_SEED = 42 # the starting point for computer's mathematical formula