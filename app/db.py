"""Postgres with pgvector: one table of chunks, each with its embedding and its citation."""

import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL, EMBED_DIM

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          serial PRIMARY KEY,
    document    text NOT NULL,      -- "FAA-H-8083-15B Instrument Flying Handbook"
    chapter     text NOT NULL,
    section     text NOT NULL,
    page_start  text NOT NULL,      -- printed page labels, e.g. "7-12"
    page_end    text NOT NULL,
    content     text NOT NULL,
    embedding   vector({EMBED_DIM}) NOT NULL
);

-- Approximate nearest-neighbour index for cosine distance, the metric nomic-embed-text uses.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)  # lets psycopg send and receive vector columns as lists/arrays
    return conn


def init_db(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    conn.commit()
