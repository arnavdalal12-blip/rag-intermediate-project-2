# 🔎 Intermediate RAG Pipeline

A Retrieval-Augmented Generation (RAG) project that goes beyond a basic
"embed and cosine-search" demo. It combines **hybrid retrieval**
(semantic + keyword search), **cross-encoder reranking**, and **grounded
generation** with Claude — the kind of architecture you'd actually reach
for in a production system.

```
                ┌─────────────┐
   Documents ─▶ │  Chunking   │
                └──────┬──────┘
                       ▼
                ┌─────────────┐
                │ Embeddings  │──────┐
                └─────────────┘      │
                       │             ▼
                       ▼      ┌─────────────┐
                ┌─────────────┐│  BM25 Index │
                │ FAISS Index ││ (keyword)   │
                └──────┬──────┘└──────┬──────┘
                       │             │
        Query ─────────┼─────────────┘
                       ▼
                ┌─────────────────┐
                │  Score Fusion    │  (weighted semantic + keyword)
                └────────┬─────────┘
                         ▼
                ┌─────────────────┐
                │ Cross-Encoder    │
                │   Reranker       │
                └────────┬─────────┘
                         ▼
                ┌─────────────────┐
                │  Claude (LLM)    │──▶ Grounded answer + cited sources
                └─────────────────┘
```

## ✨ Features

- **Smart chunking** — recursive, separator-aware splitting (paragraph →
  sentence → hard fallback) instead of naive fixed-size slicing.
- **Hybrid retrieval** — fuses dense semantic search (FAISS +
  sentence-transformers) with keyword search (BM25) so exact terms,
  codes, and names aren't lost to embedding similarity alone.
- **Cross-encoder reranking** — a second-stage model re-scores the fused
  candidate set for much better precision than either retriever alone.
- **Grounded generation** — Claude answers strictly from retrieved
  context and cites which chunk(s) it used; it says so if the answer
  isn't in the documents rather than making things up.
- **Persistence** — the FAISS index and chunk metadata are saved to disk,
  so you only pay the embedding cost once.
- **Multiple interfaces** — CLI (one-shot, chat mode) and a Streamlit UI.
- **Evaluation harness** — a minimal recall@k script to sanity-check
  retrieval quality when you tune chunking or retrieval parameters.
- **Tests** — unit tests for chunking and keyword search.

## 📁 Project Structure

```
rag-intermediate-project/
├── config.py                # all tunable parameters in one place
├── cli.py                   # command-line interface
├── app.py                   # Streamlit UI
├── evaluate.py               # retrieval evaluation script
├── data/sample_docs/         # example documents (swap in your own)
├── src/
│   ├── document_loader.py    # .txt / .md / .pdf ingestion
│   ├── chunking.py           # recursive text splitter
│   ├── embeddings.py         # sentence-transformers wrapper
│   ├── vector_store.py       # FAISS index with save/load
│   ├── bm25_search.py        # keyword search
│   ├── reranker.py           # cross-encoder reranking
│   ├── retriever.py          # hybrid retrieval + score fusion
│   ├── generator.py          # Claude API call + prompt construction
│   └── rag_pipeline.py       # orchestrates the full flow
├── tests/test_pipeline.py    # unit tests
└── requirements.txt
```

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/rag-intermediate-project.git
cd rag-intermediate-project
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your API key (free)

This project uses Google Gemini's free tier for answer generation — no
credit card required.

```bash
cp .env.example .env
# then edit .env and add your GEMINI_API_KEY
```

Get a free key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

### 3. Build the index

The repo ships with three sample documents about a fictional company
("Nimbus Cloud Storage") so you can try it immediately. Swap in your own
`.txt`, `.md`, or `.pdf` files under `data/sample_docs/` any time.

```bash
python cli.py ingest
```

### 4. Ask questions

```bash
python cli.py ask "What is the refund policy?"
```

Or start an interactive session:

```bash
python cli.py chat
```

Or launch the web UI:

```bash
streamlit run app.py
```

## ⚙️ Configuration

All tunable parameters live in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `chunk_size` | 500 | Max characters per chunk |
| `chunk_overlap` | 100 | Overlap between consecutive chunks |
| `embedding_model` | `all-MiniLM-L6-v2` | Local sentence-transformers model |
| `top_k_semantic` / `top_k_bm25` | 10 | Candidates pulled from each retriever |
| `top_k_final` | 4 | Chunks sent to the LLM after reranking |
| `hybrid_alpha` | 0.5 | Weight toward semantic vs. keyword score (0=BM25 only, 1=semantic only) |
| `use_reranker` | `True` | Toggle the cross-encoder reranking stage |
| `generation_model` | `gemini-2.0-flash` | Gemini model used for answer generation |

## 🧪 Evaluating retrieval quality

`evaluate.py` runs a small labeled set of (question, expected source
file) pairs through the retriever and reports recall@k — useful when
you're tuning `chunk_size`, `hybrid_alpha`, or swapping embedding models.

```bash
python evaluate.py
```

Edit the `EVAL_SET` list in `evaluate.py` to match your own documents.

## 🧵 Running tests

```bash
pytest tests/
```

## 🔧 Extending this project

Ideas for taking it further:
- Swap FAISS for a hosted vector DB (Pinecone, Qdrant, Weaviate) for
  multi-user or larger-scale deployments.
- Add conversation memory so follow-up questions can reference prior
  turns.
- Add a feedback loop (thumbs up/down on answers) to build your own
  eval set over time.
- Support additional file types (`.docx`, `.html`, `.csv`) in
  `document_loader.py`.
- Add query rewriting/expansion before retrieval for multi-part
  questions.

## 📄 License

MIT — see [LICENSE](LICENSE).
