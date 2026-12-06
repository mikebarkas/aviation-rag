"""Settings read from environment variables, with defaults for local development."""

import os
from pathlib import Path

# Same models and the same configurable Ollama URL as the plain Python version in app/.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.1:8b")

# langchain-postgres goes through SQLAlchemy, which needs the driver in the URL: "+psycopg".
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5432/rag"
)

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))

# Own table, so this version and the plain one (table "chunks") run side by side.
TABLE = "lc_chunks"

# nomic-embed-text returns 768-dimension vectors.
EMBED_DIM = 768
