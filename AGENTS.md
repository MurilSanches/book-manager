# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

Semantic search chatbot for books using SentenceBERT embeddings + FAISS vector index, served via a Gradio web interface. The UI and user-facing text are in Portuguese.

## Setup & Commands

```bash
# Install dependencies (use the .venv virtual environment)
pip install -r requirements.txt

# Build the FAISS index (one-time, ~5-15 min, requires D:\projetos\Books.csv)
python indexer.py

# Start the chatbot at http://localhost:7860
python app.py

# Optional: fine-tune the embedding model on same-author book pairs (~10-30 min)
python fine_tune.py
python indexer.py   # re-index with the fine-tuned model

# Evaluate and compare models (SBERT base vs fine-tuned vs TF-IDF)
python evaluate.py
```

There is no test suite. `evaluate.py` serves as the benchmarking/validation step.

## Architecture

**Offline pipeline (run once):**
- `indexer.py` reads `D:\projetos\Books.csv` (latin-1, ~271k books), builds embedding strings as `"Title by Author (Year) — Publisher"`, batch-encodes with SentenceBERT, L2-normalizes, and writes `index/books.faiss` (IndexFlatIP) + `index/metadata.pkl`.
- `fine_tune.py` trains SentenceBERT using `MultipleNegativesRankingLoss` on same-author book pairs (≤20 pairs/author to avoid batch contamination), saves to `model/books-sbert/`.

**Online inference path (per user query):**
1. `app.py` encodes the query with SentenceBERT using `all-MiniLM-L6-v2` even if `model/books-sbert/` exists.
2. Calls `search.py:BookSearch.search(query_vec, k)` — FAISS inner-product search on normalized vectors equals cosine similarity.
3. Formats top-k results as markdown and returns them to the Gradio chat UI.

**Key files:**
| File | Role |
|------|------|
| `app.py` | Gradio chatbot: query parsing, embedding, result formatting |
| `search.py` | `BookSearch` class — loads index/metadata, exposes `search()` |
| `indexer.py` | One-time index builder |
| `fine_tune.py` | Domain fine-tuning with `MultipleNegativesRankingLoss` |
| `evaluate.py` | Hit@k, MRR@10, latency benchmarks; outputs PNG bar charts |

## Runtime Artifacts

Generated files that are not source code:
- `index/books.faiss` — ~398 MB vector index
- `index/metadata.pkl` — ~46 MB book metadata list
- `model/books-sbert/` — ~87 MB fine-tuned model weights

`app.py` checks for the index at startup via `BookSearch.is_ready()` and prints a clear error if it is missing.

## Key Implementation Details

- **Number of results:** `app.py` extracts `k` from the query via regex (e.g., "top 5", "10 livros"); defaults to 5.
- **Similarity metric:** cosine similarity implemented as inner product on L2-normalized vectors (`IndexFlatIP`).
- **Gradio version:** 5.x — API may differ from Gradio 3/4.
- **External data dependency:** The CSV (`D:\projetos\Books.csv`) lives outside the repo; indexing will fail without it.
