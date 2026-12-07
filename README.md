# rag-pdf-assistant

Upload PDFs, ask questions about them, and get answers that cite the page each answer came from.
Built with Python, Streamlit, PyMuPDF, Sentence Transformers, ChromaDB or PostgreSQL + pgvector, and the official Gemini, OpenAI and Anthropic SDKs. No LangChain or LlamaIndex.

![PDF Assistant answering a question with a page citation](screenshot.png)

## How it works

Indexing (`ingestion.py`, `embeddings.py`, `vector_store.py` / `pgvector_store.py`):

1. PyMuPDF extracts text page by page. Pages without text are skipped (no OCR).
2. Each page is split into chunks by character count, breaking at whitespace. Chunks never cross pages.
3. Chunks are embedded with Sentence Transformers (normalized vectors) and upserted into Chroma or pgvector by `chunk_id`.

Answering (`rag.py`, `tools.py`, `llm/`):

1. The model gets one tool, `search_documents(query, top_k)`, through the provider's native function calling. The first request requires a tool call, so every question is searched.
2. Each tool call is looked up in a registry, its arguments are validated with Pydantic, and `retrieval.py` embeds the query and searches the store. The model gets chunk IDs and text back. Up to 3 rounds.
3. A final call with no tools returns structured JSON (`answer`, `answer_found`, `cited_chunk_ids`), validated with Pydantic.
4. Each cited ID is checked against the chunks the tools returned. Citations (filename, page, chunk text) are built from stored metadata. Unknown IDs are dropped and logged.

The Streamlit app (`app.py`) groups citations by page and shows each cited chunk's text.

## Design decisions

- `doc_id` is the SHA-256 of the PDF bytes; `chunk_id` is `{doc_id}:{page_number}:{chunk_index}`. Uploading the same PDF again adds nothing.
- Chunk size and overlap are in characters, and overlap stays within a page.
- The model cites chunk IDs only; it never writes page numbers or filenames.
- Embeddings are normalized; Chroma and pgvector both use cosine distance. The same model embeds documents and queries.
- `VectorStore` (`vector_store.py`) and `LLMProvider` (`llm/base.py`) are interfaces. Each provider adapter handles its own SDK format; `rag.py` imports no SDK.
- PDF text is treated as data, not instructions, in both system prompts.
- Gemini's automatic function calling is disabled so tool calls go through our own registry and validation.
- Answers are always in English, whatever the question's language.
- Only the last 3 question/answer pairs are sent as plain text history; old tool calls are not resent.

## Setup

Tested with Python 3.12 on Windows. On Windows, PyMuPDF needs the Microsoft Visual C++ Redistributable (x64).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Then fill in `.env`. The embedding model (about 90 MB) downloads on first use.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai` or `anthropic` |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | empty | Required when using Gemini |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | empty | Required when using OpenAI |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | empty | Required when using Claude |
| `VECTOR_BACKEND` | `chroma` | `chroma` or `pgvector` |
| `DATABASE_URL` | empty | PostgreSQL connection string, for pgvector |
| `DATA_DIR` | `data` | Chroma files are stored in `DATA_DIR/chroma` |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `1000`, `200` | Characters |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Changing it requires re-indexing |
| `TOP_K` | `5` | Default number of chunks per search |

No model names are hard-coded; set them in `.env`.

To try pgvector with Docker:

```powershell
docker run -d --name rag-pgvector -e POSTGRES_USER=rag -e POSTGRES_PASSWORD=rag -e POSTGRES_DB=rag -p 5432:5432 pgvector/pgvector:pg17
```

and set `VECTOR_BACKEND=pgvector` and `DATABASE_URL=postgresql://rag:rag@localhost:5432/rag`.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false
```

Tests (all LLM calls are mocked):

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
```

## Testing status

- Gemini (free tier) is the provider tested live.
- The OpenAI and Claude adapters were built with mocked tests only: the real SDK clients run against canned HTTP responses. They have not been run against the live APIs.
- The pgvector tests run only when `DATABASE_URL` points to a live database. They were not run live on the development machine, so pgvector has not been tested against a real PostgreSQL.

## Evaluation

`evaluate.py` indexes the PDF named in `eval_questions.json` into a fresh temporary index, runs retrieval for each question (no LLM calls), and reports hit rate@k and MRR@k for k = 1, 3, 5, plus the questions whose page was not in the top 5. Options: `--chunk-size` and `--backend chroma|pgvector`.

`eval_questions.json` has 15 questions about a 10-page PDF of revision notes on tool calling, embeddings and RAG, each with the page that holds the answer. The PDF is included as `data/revision-notes.pdf`.

Results (Chroma, overlap 200, `all-MiniLM-L6-v2`):

| Chunk size | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@1 | MRR@3 | MRR@5 | Not in top 5 |
|---|---|---|---|---|---|---|---|---|
| 1000 | 20 | 0.667 | 0.933 | 1.000 | 0.667 | 0.800 | 0.817 | 0 |
| 500 | 44 | 0.667 | 0.933 | 0.933 | 0.667 | 0.778 | 0.778 | 1 |

```powershell
.\.venv\Scripts\python.exe evaluate.py --chunk-size 1000
.\.venv\Scripts\python.exe evaluate.py --chunk-size 500
```

## Limitations

- No OCR: scanned PDFs have no extractable text and are rejected. Text from images and the layout of tables are lost.
- Encrypted PDFs are rejected.
- Uploaded files are not saved; only their chunks are stored. Documents cannot be deleted from the app.
- If the model marks an answer as found but cites no valid chunk, the answer is shown without citations.
- The evaluation is small (15 questions, one PDF) and measures retrieval only, not answer quality.
- The evaluation checks pages, not chunks: a hit means a chunk from the right page was retrieved, which is not always the chunk that holds the answer.
- The pgvector table's vector size is fixed by the embedding model used when it was created.
