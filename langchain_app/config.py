"""Settings read from environment variables, with defaults for local development."""

import os
from pathlib import Path

# Same models and the same configurable Ollama URL as the plain Python version in app/.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.1:8b")

# Context window for the chat model, in tokens. Without it Ollama picks a default from the
# machine's memory (32,768 on a Mac with a large GPU, often 4,096 on a small server) and
# silently cuts longer prompts, losing sources or the system prompt. The largest prompt,
# top_k 20, is about 7,000 tokens (6,902 measured), plus up to about 500 for the answer.
CHAT_CONTEXT = 16384

# langchain-postgres goes through SQLAlchemy, which needs the driver in the URL: "+psycopg".
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5432/rag"
)

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))

# Own table, so this version and the plain one (table "chunks") run side by side.
TABLE = "lc_chunks"

# nomic-embed-text returns 768-dimension vectors.
EMBED_DIM = 768
