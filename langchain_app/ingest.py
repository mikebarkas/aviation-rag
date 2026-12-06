"""Ingest with LangChain: load the handbook, split it, embed and store the chunks.

Run with:  python -m langchain_app.ingest
Running it again recreates the table, so it is safe to repeat.
"""

import re
import time
import urllib.request

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_postgres import Column
from langchain_postgres.v2.indexes import DistanceStrategy, HNSWIndex
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_app.config import DATA_DIR, EMBED_DIM, TABLE
from langchain_app.store import engine, vector_store

PDF = "FAA-H-8083-15B.pdf"
URL = "https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/aviation/FAA-H-8083-15B.pdf"
DOCUMENT = "FAA-H-8083-15B Instrument Flying Handbook"

# Same sizes as the plain version, so the chunkers can be compared.
CHUNK_CHARS = 1500
OVERLAP_CHARS = 200

# Same pages as the plain version: chapters 1-11 ("7-12") and the glossary ("G-3").
PAGE_LABEL = re.compile(r"^(\d+|G)-\d+$")

BATCH = 32


def download() -> None:
    """Fetch the PDF into DATA_DIR if it is not there yet (shared with the plain version)."""
    path = DATA_DIR / PDF
    if path.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(URL, partial)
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
    return splitter.split_documents(pages)


def main() -> None:
    download()
    started = time.time()
    chunks = load_chunks()
    print(f"Split {PDF} into {len(chunks)} chunks")

    engine().init_vectorstore_table(
        table_name=TABLE,
        vector_size=EMBED_DIM,
        metadata_columns=[Column("document", "TEXT"), Column("page", "TEXT")],
        store_metadata=False,  # no JSON column: only the columns above are kept
        overwrite_existing=True,  # drop and recreate, so ingest can run again
    )
    store = vector_store()
    for i in range(0, len(chunks), BATCH):
        store.add_documents(chunks[i : i + BATCH])
        print(f"  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}")

    # Built after loading, like the plain version's HNSW cosine index.
    store.apply_vector_index(HNSWIndex(distance_strategy=DistanceStrategy.COSINE_DISTANCE))
    print(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
