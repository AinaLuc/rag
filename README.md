# RAG — document Q&A service

A compact Retrieval-Augmented Generation service: upload a PDF, and ask questions grounded in its content. Built to understand the full pipeline end to end — extraction, chunking, embeddings, vector search, grounded prompting — without a framework hiding the moving parts.

## API

| Endpoint | Body | Returns |
| --- | --- | --- |
| `POST /upload/` | `file` (PDF) | Processes and indexes the document |
| `POST /query/` | `query` (form field) | Answer grounded in the top-3 chunks |

```bash
curl -F "file=@product_details.pdf" http://localhost:8000/upload/
curl -F "query=What is the return policy?" http://localhost:8000/query/
```

## How it works

```mermaid
flowchart LR
  P[PDF upload] --> E[PyPDF2 text extraction]
  E --> C[RecursiveCharacterTextSplitter<br/>500 chars · 100 overlap]
  C --> V[OpenAI embeddings<br/>1536-dim]
  V --> F[(FAISS L2 index)]
  Q[Question] --> QE[Query embedding]
  QE --> F
  F --> R[Top-3 chunks]
  R --> G[GPT-4 prompt<br/>context + question]
  G --> A[Answer]
```

- `PyPDF2` extracts text per page.
- `RecursiveCharacterTextSplitter` chunks with 500/100 settings.
- `text-embedding-ada-002` embeddings stored in a FAISS `IndexFlatL2`.
- Retrieval returns the 3 nearest chunks, injected into a grounded GPT-4 prompt.

## Stack

`Python` · `FastAPI` · `LangChain` · `OpenAI` · `FAISS` · `PyPDF2` · `Uvicorn`

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env
uvicorn rag:app --reload
```

Docs at `http://localhost:8000/docs`.

## Limitations / next steps

- The FAISS index and chunk map live **in memory** — re-upload after a restart. A persistent store (pgvector, Qdrant, Chroma) is the obvious upgrade.
- One global index, no per-document or per-user collections yet.
- No re-ranking or hybrid (BM25 + vector) search.
- No citation spans returned with the answer.

These are deliberate trade-offs for a readable baseline; the value of the repo is that the whole pipeline fits in one file.
