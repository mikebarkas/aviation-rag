# aviation-rag, LangChain version

The pipeline from [app/](../app), built again with LangChain to compare the two. It has its own dependencies, Docker image, Compose service (`api-langchain`, port 8001) and table (`lc_chunks`). It imports nothing from `app/`.

> Study material only. Not for flight. Verify against current FAA publications.

| Step | Plain Python ([app/](../app)) | LangChain (this folder) |
|---|---|---|
| Load | pypdf, reading the font of every text run | `PyPDFLoader`: one `Document` per page |
| Chunk | own splitter within each section, 1,500 / 200 characters | `RecursiveCharacterTextSplitter`, 1,500 / 200 characters; the glossary one chunk per term |
| Embed | HTTP call to Ollama | `OllamaEmbeddings`, subclassed to add nomic prefixes ([store.py](store.py)) |
| Store | own `chunks` table and SQL | `PGVectorStore` with `init_vectorstore_table` and `HNSWIndex` |
| Retrieve | SQL `ORDER BY embedding <=> %s` | `similarity_search_with_score` |
| Answer | HTTP call to Ollama | `ChatPromptTemplate \| ChatOllama \| StrOutputParser` |

Both use the same models, system prompt, chunk sizes, page range and API shape. Since #10, this version splits the glossary differently (see [Glossary](#glossary)).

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
| Chunks | 909 | 1,388: 853 from the chapters, 535 glossary entries |
| Median length | 1,101 characters | 1,453 characters in the chapters, 127 in the glossary |
| Shortest | 72 characters | 51 characters in the chapters, 15 in the glossary ("OM. Outer marker.") |
| Chunks that span two pages | 229 | 0 |
| Citation | chapter, heading path, printed page | printed page only |

- **Sections are lost.** `PyPDFLoader` gives text and a page label (`page_label`, for example `7-12`) and nothing about chapters or headings. Citations still have the right page, but not "Holding Procedures > Standard Entry Procedures". The plain version also embeds the heading path with each chunk, which this version cannot do.
- **Figures are kept as text.** Chart labels, instrument readouts and figure captions end up in chunks (page 7-40 starts with "4300 4200 4100 ..." from an altimeter tape). The plain version drops them by font.
- **Chunks never cross a page.** The splitter works page by page, so a sentence that runs over a page break is cut in two. Chunk boundaries follow size, not sections, so one chunk can hold the end of one topic and the start of the next.
- **Leftovers.** The splitter leaves 4 chunks that hold only a page label, such as "7-62". Ingest drops chunks under 50 characters. Hyphenated words at line ends are not rejoined.

### Glossary

The splitter put 10 or more unrelated glossary terms in each chunk, and such a chunk's embedding matches none of its terms well: the AIRMET entry on page G-1 was never retrieved. Ingest now gives each entry its own chunk ([ingest.py](ingest.py), `split_glossary`):

- An entry starts a line, with its term and a period: "AIRMET. Inflight weather advisory ..."
- A definition can wrap onto a line that also starts with a capital and a period ("GPS units."), so a new entry starts only after the previous one has ended with a period
- The running header "Glossary" is dropped. An entry that runs onto the next page stays whole and is cited with the page where it starts

This gives 535 entries in place of 65 chunks, 125 of them pointers such as "DA. See decision altitude." Glossary entries now often rank first: for "What are the leans?" the entry on G-10 is at cosine distance 0.17, the chapter text on 3-5 at 0.37. This is a step away from LangChain's own tools: the splitter knows nothing about glossaries, so this part is written by hand, as in the plain version.

### Answers

Six questions sent to both versions (`top_k` 5), before the evals and the glossary change:

| Question | Plain | LangChain |
|---|---|---|
| Three standard holding pattern entries | correct, cites 10-11 to 10-12 | correct, cites 10-12 |
| Standard rate turn | correct, 3°/s, cites glossary and 7-19 | correct, cites 7-51, 7-19 and the glossary |
| The leans | correct, cites 3-5 | correct, cites 3-5 |
| Primary pitch instrument, straight-and-level | altimeter, cites 6-10 | altimeter, cites 6-22 and 7-11, wording less clear |
| Vacuum system failure | monitor the gauge, practice partial panel | restore, use remaining instruments, tell ATC |
| When can you descend below DA? | misreads a passage on page 1-30 | the same misreading, same page |

Retrieval found the same key pages for every question, often in a different order. Answers differ in detail, not in substance. The DA question shows a problem in both versions: the rule is in 14 CFR 91.175, which is not ingested, and both answer from an unrelated sentence instead of saying the sources do not cover it. The [evals](#evals) caught this, and since the glossary change the LangChain version answers from the definition of decision altitude on G-5.

### What the framework saves and what it hides

- **Saves:** about 370 lines of code against 470, mostly from not writing the PDF parser, the SQL and the HTTP calls. Swapping the store, model or loader is a one-line change.
- **Hides:** nomic-embed-text's task prefixes. `OllamaEmbeddings` sends text unchanged, so questions and passages are embedded without them unless you subclass it. `PGVectorStore` calls the async methods (`aembed_query`, `aembed_documents`), so overriding only the sync methods would have silently changed nothing.
- **Hides:** the table layout and SQL. `init_vectorstore_table` creates the table and `overwrite_existing=True` drops it. Metadata goes into a JSON column unless you declare columns. Here `document` and `page` are columns and the JSON column is off.
- **Hides:** transactions. `add_documents` commits every call on its own, so a reload cannot be one transaction as in the plain version. Ingest loads a staging table (`lc_chunks_new`) and swaps it in with SQL at the end, so the API keeps answering during a reload and a failed run changes nothing.
- **Costs:** 71 locked packages against 30. `PyPDFLoader` lives in `langchain-community`, which warns at import that it is being sunset, with no standalone package for it yet. The database URL needs SQLAlchemy's `postgresql+psycopg://` form.

## Evals

Seven questions written by an instrument flight instructor, in [evals/questions.toml](../evals/questions.toml). [evals/run.py](../evals/run.py) sends each to `/ask` over HTTP and checks the response:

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

7 of 7 pass. Retrieval finds an expected page for all 5 answerable questions.

| Question | Expected | Result |
|---|---|---|
| What are the three standard holding pattern entry procedures? | 10-11, 10-12 | ✅ rank 1, cites 10-12 |
| What are the leans? | 3-5, G-10 | ✅ rank 1, cites G-10 |
| What is magnetic compass acceleration error? | 5-13, G-1 | ✅ rank 1, cites G-1 |
| What are the required fuel reserves for an IFR flight under FAR 91.167? | decline: 14 CFR 91.167 is not ingested | ✅ declines |
| When is supplemental oxygen required for the flight crew? | decline: 14 CFR 91.211 is not ingested | ✅ declines |
| What is the difference between an AIRMET and a SIGMET? | G-1 and G-16 | ✅ rank 2, cites G-16 and G-1 |
| When can you descend below DA? | G-5 | ✅ rank 1, cites G-5 |

The checks confirm the right page is found and cited, not that the wording is right. The expected answer for DA is in its note in `questions.toml`, for a reader to compare: "You cannot descend below DA. If the required visual reference to continue the approach has not been established, a missed approach must be initiated at DA."

### What changed the results

| Change | Passed | Retrieval hit rate |
|---|---|---|
| First run (#7) | 4 of 6 | 3 of 4 |
| One chunk per glossary term (#10) | 4 of 6 | 4 of 4 |
| Expected pages reviewed by the instructor (#10) | 6 of 6 | 5 of 5 |
| A second question the handbook cannot answer (#13) | 7 of 7 | 5 of 5 |

- **First run.** AIRMET vs. SIGMET failed: the glossary chunk with AIRMET (G-1) was not retrieved, so the answer declined. "When can you descend below DA?" was a decline question, and the answer misread a sentence on page 1-30 about descending below DA when going missed.
- **One chunk per glossary term.** AIRMET vs. SIGMET passed, with both entries cited. Two other answers changed. "What are the leans?" now cited the glossary entry on G-10, which was not an expected page. The DA answer moved from page 1-30 to the definition of decision altitude on G-5.
- **Expected pages reviewed.** The G-10 entry is the handbook's own definition of the leans, so it was added as an expected page, as G-1 already was for compass acceleration error. The G-5 definition answers the DA question as the instructor wants it answered, so DA became an answerable question with G-5 expected.

Other fixes listed in #10, a prompt change and a second check on the answer, were not needed. That left one question testing declines, so #13 added a second: supplemental oxygen, which the handbook mentions only for hypoxia, night vision and the makeup of the atmosphere. It declined from the start; it is there to catch a later change that makes the model answer from memory.

Writing the evals found two bugs, both fixed:

- **Citation lists.** Answers that cite `[1, 4]` were not marked as citing those sources, because the pattern matched only `[1]`.
- **Context window.** Without `num_ctx`, Ollama picks a context size from the machine's memory: 32,768 tokens on a Mac with a large GPU, often 4,096 on a small server. At 4,096 a `top_k` 20 prompt was cut from 6,902 to 2,050 tokens with no error, and the answer was wrong and cited nothing. It is now set to 16,384 ([config.py](config.py)).

Matching decline wording is fragile: the first CI run declined with a wording the pattern did not know yet ("There is no information in the provided sources"). A new wording shows up as a failed check, and is added to the pattern in `run.py`.

### Run time in GitHub Actions

A standard runner has no GPU, so Ollama embeds and answers on the CPU. One run takes 10 to 25 minutes, depending on the runner:

| Step | Time |
|---|---|
| Start Ollama, pull the models (4.9 GB) | about 1 minute |
| Start the database and service | about 30 seconds |
| Ingest: embed 1,388 chunks | 4 to 9 minutes |
| Evals: 7 answers from `llama3.1:8b` | 4 to 14 minutes |

The same runner image has taken from about 35 seconds to 2⅓ minutes per answer: runners do not all have the same CPU. The models are not cached, because pulling them takes about 20 seconds. The PDF is cached so each run does not download it from faa.gov.
