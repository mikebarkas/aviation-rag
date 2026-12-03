"""Ingest: download the handbook, chunk it, embed every chunk, store chunks in Postgres.

Run with:  python -m app.ingest
Running it again replaces the document's chunks, so it is safe to repeat.
"""

import time

import numpy as np

from app.config import DATA_DIR
from app.db import connect, init_db
from app.download import download_all
from app.ollama import DOCUMENT_PREFIX, embed
from app.pdf import chunk_pdf

PDF = "FAA-H-8083-15B.pdf"
DOCUMENT = "FAA-H-8083-15B Instrument Flying Handbook"
BATCH = 32


def main() -> None:
    download_all()

    started = time.time()
    chunks = chunk_pdf(DATA_DIR / PDF)
    print(f"Parsed {len(chunks)} chunks from {PDF}")

    with connect() as conn:
        init_db(conn)
        conn.execute("DELETE FROM chunks WHERE document = %s", (DOCUMENT,))

        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]
            # Embed the heading path with the text: "Holding Procedures > DME Holding" is
            # often the best clue to what a passage is about.
            texts = [
                f"{DOCUMENT_PREFIX}{c.chapter} > {c.section}\n{c.text}" for c in batch
            ]
            vectors = embed(texts)
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks
                       (document, chapter, section, page_start, page_end, content, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    [
                        (DOCUMENT, c.chapter, c.section, c.page_start, c.page_end, c.text,
                         np.array(v))
                        for c, v in zip(batch, vectors)
                    ],
                )
            print(f"  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}")
        conn.commit()

    print(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
