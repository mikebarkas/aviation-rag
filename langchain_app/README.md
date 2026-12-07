# aviation-rag, LangChain version

The pipeline from [app/](../app), built again with LangChain to compare the two. It has its own dependencies, Docker image, Compose service (`api-langchain`, port 8001) and table (`lc_chunks`). It imports nothing from `app/`.

> Study material only. Not for flight. Verify against current FAA publications.

| Step | Plain Python ([app/](../app)) | LangChain (this folder) |
|---|---|---|
| Load | pypdf, reading the font of every text run | `PyPDFLoader`: one `Document` per page |
| Chunk | own splitter within each section, 1,500 / 200 characters | `RecursiveCharacterTextSplitter`, 1,500 / 200 characters |
| Embed | HTTP call to Ollama | `OllamaEmbeddings`, subclassed to add nomic prefixes ([store.py](store.py)) |
| Store | own `chunks` table and SQL | `PGVectorStore` with `init_vectorstore_table` and `HNSWIndex` |
| Retrieve | SQL `ORDER BY embedding <=> %s` | `similarity_search_with_score` |
| Answer | HTTP call to Ollama | `ChatPromptTemplate \| ChatOllama \| StrOutputParser` |

Both use the same models, system prompt, chunk sizes, page range and API shape.

## Run it

```sh
docker compose up -d --build
docker compose exec api-langchain python -m langchain_app.ingest   # about a minute

curl -s localhost:8001/ask -H 'content-type: application/json' \
  -d '{"question": "What are the three standard holding pattern entry procedures?"}'
```

`/ask` takes the same request and returns the same shape as the plain version on port 8000. `chapter` and `section` are always empty (see below).

## Comparison

### Chunks

| | Plain | LangChain |
|---|---|---|
| Chunks | 909 | 918 |
| Median length | 1,101 characters | 1,454 characters |
| Shortest | 72 characters | 51 characters |
| Chunks that span two pages | 229 | 0 |
| Citation | chapter, heading path, printed page | printed page only |

- **Sections are lost.** `PyPDFLoader` gives text and a page label (`page_label`, for example `7-12`) and nothing about chapters or headings. Citations still have the right page, but not "Holding Procedures > Standard Entry Procedures". The plain version also embeds the heading path with each chunk, which this version cannot do.
- **Figures are kept as text.** Chart labels, instrument readouts and figure captions end up in chunks (page 7-40 starts with "4300 4200 4100 ..." from an altimeter tape). The plain version drops them by font.
- **Chunks never cross a page.** The splitter works page by page, so a sentence that runs over a page break is cut in two. Chunk boundaries follow size, not sections, so one chunk can hold the end of one topic and the start of the next.
- **Leftovers.** The splitter leaves 4 chunks that hold only a page label, such as "7-62". Ingest drops chunks under 50 characters. Hyphenated words at line ends are not rejoined.

### Answers

Six questions sent to both versions (`top_k` 5):

| Question | Plain | LangChain |
|---|---|---|
| Three standard holding pattern entries | correct, cites 10-11 to 10-12 | correct, cites 10-12 |
| Standard rate turn | correct, 3°/s, cites glossary and 7-19 | correct, cites 7-51, 7-19 and the glossary |
| The leans | correct, cites 3-5 | correct, cites 3-5 |
| Primary pitch instrument, straight-and-level | altimeter, cites 6-10 | altimeter, cites 6-22 and 7-11, wording less clear |
| Vacuum system failure | monitor the gauge, practice partial panel | restore, use remaining instruments, tell ATC |
| When can you descend below DA? | misreads a passage on page 1-30 | the same misreading, same page |

Retrieval found the same key pages for every question, often in a different order. Answers differ in detail, not in substance. The DA question shows a problem in both versions: the rule is in 14 CFR 91.175, which is not ingested, and both answer from an unrelated sentence instead of saying the sources do not cover it. The [evals](#evals) catch this.

### What the framework saves and what it hides

- **Saves:** about 340 lines of code against 470, mostly from not writing the PDF parser, the SQL and the HTTP calls. Swapping the store, model or loader is a one-line change.
- **Hides:** nomic-embed-text's task prefixes. `OllamaEmbeddings` sends text unchanged, so questions and passages are embedded without them unless you subclass it. `PGVectorStore` calls the async methods (`aembed_query`, `aembed_documents`), so overriding only the sync methods would have silently changed nothing.
- **Hides:** the table layout and SQL. `init_vectorstore_table` creates the table and `overwrite_existing=True` drops it. Metadata goes into a JSON column unless you declare columns. Here `document` and `page` are columns and the JSON column is off.
- **Hides:** transactions. `add_documents` commits every call on its own, so a reload cannot be one transaction as in the plain version. Ingest loads a staging table (`lc_chunks_new`) and swaps it in with SQL at the end, so the API keeps answering during a reload and a failed run changes nothing.
- **Costs:** 71 locked packages against 30. `PyPDFLoader` lives in `langchain-community`, which warns at import that it is being sunset, with no standalone package for it yet. The database URL needs SQLAlchemy's `postgresql+psycopg://` form.

## Evals

Six questions written by an instrument flight instructor, in [evals/questions.toml](../evals/questions.toml). [evals/run.py](../evals/run.py) sends each to `/ask` over HTTP and checks the response:

| Check | For | Passes when |
|---|---|---|
| `retrieved` | answerable questions | an expected page is among the sources (every expected page, for questions that need more than one) |
| `answered` | answerable questions | the answer does not say the sources do not answer |
| `cited` | answerable questions | the answer cites a source on an expected page |
| `declined` | questions the handbook cannot answer | the answer says so, and cites nothing |
| `valid refs` | all | every `[n]` in the answer is a source that was returned |
| `flags` | all | the response's `cited` flags match the `[n]` in the answer |

Run them locally, with the service up and the handbook ingested:

```sh
python3 evals/run.py        # -v prints every answer, --url points at another host
```

It needs only the standard library and exits with status 1 if any question fails. The [Evals workflow](../.github/workflows/evals.yml) runs the same script in GitHub Actions on pull requests that change this folder or the evals, and on demand, and puts the results in the job summary.

### Results

4 of 6 pass. Retrieval finds an expected page for 3 of the 4 answerable questions.

| Question | Expected | Result |
|---|---|---|
| What are the three standard holding pattern entry procedures? | 10-11, 10-12 | ✅ found at rank 1, cites 10-12 |
| What are the leans? | 3-5 | ✅ rank 2, cites 3-5 |
| What is magnetic compass acceleration error? | 5-13, G-1 | ✅ rank 3, cites 5-13 |
| What are the required fuel reserves for an IFR flight under FAR 91.167? | decline: 14 CFR 91.167 is not ingested | ✅ declines |
| What is the difference between an AIRMET and a SIGMET? | G-1 and G-16 | ❌ G-1 not retrieved, so it declines |
| When can you descend below DA? | decline: 14 CFR 91.175 is not ingested | ❌ answers from a misread sentence on page 1-30 |

- **AIRMET and SIGMET:** each is defined in the glossary, AIRMET on G-1 and SIGMET on G-16. Retrieval finds G-16 but not G-1. A glossary chunk holds many unrelated terms, so its embedding matches none of them well. With only half the answer, the model declines, which is the right behavior given what it was handed.
- **DA:** page 1-30 says a pilot may descend below DA when going missed. The model presents that as the answer to a question it cannot answer from these sources. The answer looks grounded, with a real page cited, and it is wrong. This is the failure the evals matter most for.

Writing the evals found two bugs, both fixed:

- **Citation lists.** Answers that cite `[1, 4]` were not marked as citing those sources, because the pattern matched only `[1]`.
- **Context window.** Without `num_ctx`, Ollama picks a context size from the machine's memory: 32,768 tokens on a Mac with a large GPU, often 4,096 on a small server. At 4,096 a `top_k` 20 prompt was cut from 6,902 to 2,050 tokens with no error, and the answer was wrong and cited nothing. It is now set to 16,384 ([config.py](config.py)).

Matching decline wording is fragile: the first CI run declined with a wording the pattern did not know yet ("There is no information in the provided sources"). A new wording shows up as a failed check, and is added to the pattern in `run.py`.

### Run time in GitHub Actions

A standard runner has no GPU, so Ollama embeds and answers on the CPU. One run takes 15 to 25 minutes:

| Step | Time |
|---|---|
| Start Ollama, pull the models (4.9 GB) | about 1 minute |
| Start the database and service | about 30 seconds |
| Ingest: embed 918 chunks | 7½ to 8½ minutes |
| Evals: 6 answers from `llama3.1:8b` | 6½ to 14 minutes |

The same runner image answered at 1 minute per question in one run and 2⅓ minutes in the next: runners do not all have the same CPU. The models are not cached, because pulling them takes about 20 seconds. The PDF is cached so each run does not download it from faa.gov.
