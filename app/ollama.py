"""The two Ollama calls this pipeline needs: embed text and chat. Plain HTTP, no client library."""

import httpx

from app.config import CHAT_MODEL, EMBED_MODEL, OLLAMA_URL

# nomic-embed-text was trained with task prefixes. Documents and questions get different
# prefixes so a short question lands near the passage that answers it.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def embed(texts: list[str]) -> list[list[float]]:
    response = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def chat(system: str, user: str) -> str:
    response = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0},  # study answers should not vary between runs
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]
