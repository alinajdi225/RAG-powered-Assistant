"""Central configuration. Every value can be overridden with an environment variable or a .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Quieter Hugging Face output (the symlink warning is harmless on Windows)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT_DIR = Path(__file__).resolve().parent.parent

# Paths
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "notes")

# Splitting
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

# Embeddings (sentence-transformers, runs locally)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Retrieval
TOP_K = int(os.getenv("TOP_K", 4))

# Generation (Ollama)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.1))
# Run the model on the CPU only. Slower, but avoids GPU problems (no GPU, too little VRAM, driver errors).
OLLAMA_CPU_ONLY = os.getenv("OLLAMA_CPU_ONLY", "false").lower() in ("1", "true", "yes")

# How many previous chat turns (user + assistant pairs) are kept for follow-up questions
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", 4))

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
