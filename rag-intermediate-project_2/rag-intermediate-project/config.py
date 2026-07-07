"""
Central configuration for the RAG pipeline.
All tunable parameters live here so the rest of the codebase stays clean.
"""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # --- Paths ---
    data_dir: str = "data/sample_docs"
    storage_dir: str = "storage"

    # --- Chunking ---
    chunk_size: int = 500          # characters per chunk
    chunk_overlap: int = 100       # overlap between consecutive chunks

    # --- Embeddings ---
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # --- Retrieval ---
    top_k_semantic: int = 10       # candidates from vector search
    top_k_bm25: int = 10           # candidates from keyword search
    top_k_final: int = 4           # chunks kept after reranking, sent to LLM
    hybrid_alpha: float = 0.5      # weight for semantic vs bm25 in fused score (0=only bm25, 1=only semantic)

    # --- Reranking ---
    use_reranker: bool = True
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # --- Generation ---
    # Using Google Gemini's free tier by default (no billing required).
    # Get a free key at https://aistudio.google.com/apikey
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    generation_model: str = os.getenv("GENERATION_MODEL", "gemini-2.0-flash")
    max_tokens: int = 1024
    temperature: float = 0.2

    system_prompt: str = (
        "You are a helpful assistant answering questions using ONLY the "
        "provided context. If the answer isn't in the context, say you "
        "don't have enough information rather than guessing. Cite which "
        "source chunk(s) you used by their [source: ...] tag."
    )


CONFIG = Config()
