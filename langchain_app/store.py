"""The LangChain objects the pipeline is built from: embeddings, vector store and chat model."""

from functools import cache

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_postgres import PGEngine, PGVectorStore

from langchain_app.config import (
    CHAT_CONTEXT,
    CHAT_MODEL,
    DATABASE_URL,
    EMBED_MODEL,
    OLLAMA_URL,
    TABLE,
)

# Columns of their own for the citation fields, instead of a JSON blob, to keep the
# table easy to read in psql. Everything else in a Document's metadata is dropped.
METADATA_COLUMNS = ["document", "page"]


class NomicEmbeddings(OllamaEmbeddings):
    """OllamaEmbeddings with nomic-embed-text's task prefixes.

    nomic-embed-text was trained with "search_document: " and "search_query: " prefixes.
    OllamaEmbeddings sends text as it is, so without this class questions and passages are
    embedded the same way. PGVectorStore calls the async methods, so those are the ones
    that matter; the sync ones are overridden too so both behave the same.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return super().embed_documents([f"search_query: {text}"])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await super().aembed_documents([f"search_document: {t}" for t in texts])

    async def aembed_query(self, text: str) -> list[float]:
        return (await super().aembed_documents([f"search_query: {text}"]))[0]


@cache
def engine() -> PGEngine:
    return PGEngine.from_connection_string(url=DATABASE_URL)


def embeddings() -> NomicEmbeddings:
    return NomicEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)


def open_store(table: str) -> PGVectorStore:
    """Open a table made by init_vectorstore_table. Cosine distance is the default strategy."""
    return PGVectorStore.create_sync(
        engine=engine(),
        embedding_service=embeddings(),
        table_name=table,
        metadata_columns=METADATA_COLUMNS,
    )


@cache
def vector_store() -> PGVectorStore:
    """The table the API reads from."""
    return open_store(TABLE)


def chat_model() -> ChatOllama:
    # temperature 0: study answers should not vary between runs
    return ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, temperature=0, num_ctx=CHAT_CONTEXT)
