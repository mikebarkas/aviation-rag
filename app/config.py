"""Settings read from environment variables, with defaults for local development."""

import os
from pathlib import Path

# Ollama runs outside Docker (this Mac now, a homelab server later), so its URL is configurable.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.1:8b")

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))

# nomic-embed-text returns 768-dimension vectors.
EMBED_DIM = 768
