"""Ingest with LangChain: load the handbook, split it, embed and store the chunks.

Run with:  python -m langchain_app.ingest
Running it again is safe: chunks load into a staging table, which replaces the live table
in one transaction at the end. Until then the API keeps answering from the old chunks, and
if ingest fails partway the live table is untouched.
"""

import re
import shutil
import sys
import time
import urllib.error
import urllib.request

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_postgres import Column
from langchain_postgres.v2.indexes import DistanceStrategy, HNSWIndex
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine, text

from langchain_app.config import DATABASE_URL, DATA_DIR, EMBED_DIM, TABLE
from langchain_app.store import engine, open_store

PDF = "FAA-H-8083-15B.pdf"
URL = "https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/aviation/FAA-H-8083-15B.pdf"
DOCUMENT = "FAA-H-8083-15B Instrument Flying Handbook"

# Same sizes as the plain version, so the chunkers can be compared.
CHUNK_CHARS = 1500
OVERLAP_CHARS = 200

# Same pages as the plain version: chapters 1-11 ("7-12") and the glossary ("G-3").
PAGE_LABEL = re.compile(r"^(\d+|G)-\d+$")

# The splitter leaves a few chunks holding only a page label ("7-62"). Drop them so they
# never take one of the few source slots in a prompt.
MIN_CHARS = 50

BATCH = 32

STAGING = f"{TABLE}_new"


def download() -> None:
    """Fetch the PDF into DATA_DIR if it is not there yet (shared with the plain version)."""
    path = DATA_DIR / PDF
    if path.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    partial = path.with_suffix(".part")
    try:
        # The timeout applies to every read, so a stalled transfer fails instead of hanging.
        with urllib.request.urlopen(URL, timeout=60) as response, partial.open("wb") as f:
            shutil.copyfileobj(response, f)
    except (urllib.error.URLError, TimeoutError) as e:
        partial.unlink(missing_ok=True)
        sys.exit(f"Download failed: {e}")
    partial.rename(path)  # only a complete download gets the real name


def load_chunks() -> list[Document]:
    # PyPDFLoader returns one Document per PDF page. Its metadata holds the printed page
    # label ("7-12") but nothing about chapters or headings.
    pages = PyPDFLoader(DATA_DIR / PDF).load()
    pages = [
        Document(page.page_content, metadata={"document": DOCUMENT, "page": page.metadata["page_label"]})
        for page in pages
        if PAGE_LABEL.match(page.metadata.get("page_label", ""))
    ]
    # Splits on paragraphs, then lines, then words, until pieces fit CHUNK_CHARS.
    # It splits each page on its own, so no chunk spans two pages.
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_CHARS, chunk_overlap=OVERLAP_CHARS)
    chunks = splitter.split_documents(pages)
    return [c for c in chunks if len(c.page_content.strip()) >= MIN_CHARS]


def main() -> None:
    download()
    started = time.time()
    chunks = load_chunks()
    print(f"Split {PDF} into {len(chunks)} chunks")

    # add_documents commits every batch on its own, so loading straight into the live table
    # would leave it half full while ingest runs, or for good if it fails. Load a staging
    # table instead; overwrite_existing clears one left behind by a failed run.
    engine().init_vectorstore_table(
        table_name=STAGING,
        vector_size=EMBED_DIM,
        metadata_columns=[Column("document", "TEXT"), Column("page", "TEXT")],
        store_metadata=False,  # no JSON column: only the columns above are kept
        overwrite_existing=True,
    )
    store = open_store(STAGING)
    for i in range(0, len(chunks), BATCH):
        store.add_documents(chunks[i : i + BATCH])
        print(f"  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}")

    # Built after loading, like the plain version's HNSW cosine index.
    store.apply_vector_index(
        HNSWIndex(name=f"{STAGING}_embedding_idx", distance_strategy=DistanceStrategy.COSINE_DISTANCE)
    )
    swap()
    print(f"Done in {time.time() - started:.0f}s")


def swap() -> None:
    """Replace the live table with the staging table in one transaction.

    Postgres runs DDL inside transactions, so readers see the old table or the new one,
    never neither. The primary key and index are renamed too, so their names are free for
    the next run's staging table.
    """
    with create_engine(DATABASE_URL).begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {TABLE}"))
        conn.execute(text(f"ALTER TABLE {STAGING} RENAME TO {TABLE}"))
        conn.execute(text(f"ALTER TABLE {TABLE} RENAME CONSTRAINT {STAGING}_pkey TO {TABLE}_pkey"))
        conn.execute(text(f"ALTER INDEX {STAGING}_embedding_idx RENAME TO {TABLE}_embedding_idx"))


if __name__ == "__main__":
    main()
