# aviation-rag

Retrieval-augmented generation (RAG) over the FAA *Instrument Flying Handbook* (FAA-H-8083-15B), in plain Python with no framework, so every step is visible. Answers cite chapter, section and printed page.

> Study material only. Not for flight. Verify against current FAA publications.

The same pipeline built with LangChain is in [langchain_app/](langchain_app), with a comparison of the two. It runs next to this one on port 8001.

## How it works

```
PDF ──parse──> sections ──chunk──> chunks ──embed──> Postgres + pgvector
                                                          │
question ──embed──> nearest chunks ───────────────────────┘
                         │
                         └──> llama3.1:8b, told to use only these sources ──> answer + citations
```

| Step | File | What it does |
|---|---|---|
| Download | [app/download.py](app/download.py) | Fetches the PDF from faa.gov into `data/` (not committed) |
| Parse and chunk | [app/pdf.py](app/pdf.py) | Reads font name and size of every text run to find chapters, headings, body text and printed page labels. Splits each section into chunks of about 1,500 characters with 200 characters of overlap |
| Embed | [app/ollama.py](app/ollama.py) | `nomic-embed-text` through Ollama's HTTP API, with its `search_document:` / `search_query:` prefixes |
| Store | [app/db.py](app/db.py) | One `chunks` table with a `vector(768)` column and an HNSW cosine index |
| Ingest | [app/ingest.py](app/ingest.py) | Runs the steps above. Safe to run again: it replaces the document's chunks |
| Retrieve and answer | [app/rag.py](app/rag.py) | Embeds the question, takes the closest chunks by cosine distance, and asks the chat model to answer only from them, citing `[n]` |
| API | [app/main.py](app/main.py) | FastAPI: `POST /ask` |

The PDF has no bookmarks, so structure comes from typography: 48 pt chapter titles, 12 pt and 10 pt Helvetica-Bold headings, 11 pt Times-BoldItalic subheadings, 10 pt Times body text. Figure labels use other fonts and are dropped.

## Run it

Requires Docker and [Ollama](https://ollama.com) with both models pulled:

```sh
ollama pull nomic-embed-text
ollama pull llama3.1:8b

docker compose up -d --build
docker compose exec api python -m app.ingest   # downloads the PDF, about a minute to embed
```

Ask a question:

```sh
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What are the three standard holding pattern entry procedures?"}'
```

The response holds the answer and every retrieved source. `cited` marks the sources the answer refers to, and `distance` shows how close each one was (cosine distance, lower is closer):

```json
{
  "answer": "The three standard holding pattern entry procedures are: 1. Parallel Procedure ... [1]",
  "citations": [
    {"number": 1, "document": "FAA-H-8083-15B Instrument Flying Handbook",
     "chapter": "IFR Flight", "section": "Holding Procedures > Standard Entry Procedures",
     "pages": "10-11 to 10-12", "distance": 0.2127, "cited": true, "excerpt": "..."}
  ],
  "disclaimer": "Study material only. Not for flight. Verify against current FAA publications."
}
```

Interactive API docs are at http://localhost:8000/docs.

## Configuration

Ollama runs outside Docker. By default the API reaches Ollama on the host machine. To use Ollama on another machine, copy `.env.example` to `.env` and set `OLLAMA_URL`.

| Variable | Default |
|---|---|
| `OLLAMA_URL` | `http://host.docker.internal:11434` in Docker, `http://localhost:11434` outside |
| `EMBED_MODEL` | `nomic-embed-text` |
| `CHAT_MODEL` | `llama3.1:8b` |
| `DATABASE_URL` | set by `docker-compose.yml` |

## Known limits

- One document. "When can you descend below DA?" gets "the sources do not answer": the rule is in 14 CFR 91.175, which is not ingested yet. The model declining here is the intended behavior.
- Figures and tables are not read, only their surrounding text.
- This version is not evaluated. The LangChain version is: `evals/run.py` checks retrieval, citations and declines on the questions in `evals/questions.toml`, and runs in GitHub Actions (`.github/workflows/evals.yml`). Results are in [langchain_app/README.md](langchain_app/README.md).
