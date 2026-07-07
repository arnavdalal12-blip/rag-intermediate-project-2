"""
Hybrid retriever: fuses semantic (dense/FAISS) and keyword (BM25) search
results, then optionally reranks the fused candidate set with a cross-encoder.
"""
from typing import List, Tuple
from src.chunking import Chunk
from src.vector_store import VectorStore
from src.bm25_search import BM25Search
from src.embeddings import EmbeddingModel
from src.reranker import Reranker


def _normalize_scores(scored: List[Tuple[Chunk, float]]) -> dict:
    """Min-max normalize scores to [0, 1] so semantic and BM25 scores are comparable."""
    if not scored:
        return {}
    scores = [s for _, s in scored]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    return {chunk.id: (score - lo) / span for chunk, score in scored}


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25: BM25Search,
        embedding_model: EmbeddingModel,
        reranker: Reranker = None,
        alpha: float = 0.5,
    ):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.alpha = alpha  # weight toward semantic score; (1 - alpha) toward BM25

    def retrieve(
        self,
        query: str,
        top_k_semantic: int = 10,
        top_k_bm25: int = 10,
        top_k_final: int = 4,
    ) -> List[Tuple[Chunk, float]]:
        # 1. Semantic search
        query_emb = self.embedding_model.embed_query(query)
        semantic_hits = self.vector_store.search(query_emb, top_k=top_k_semantic)

        # 2. Keyword search
        bm25_hits = self.bm25.search(query, top_k=top_k_bm25)

        # 3. Score fusion (normalize each list independently, then weighted sum)
        semantic_norm = _normalize_scores(semantic_hits)
        bm25_norm = _normalize_scores(bm25_hits)

        chunk_lookup = {c.id: c for c, _ in semantic_hits}
        chunk_lookup.update({c.id: c for c, _ in bm25_hits})

        fused_scores = {}
        for chunk_id in chunk_lookup:
            s = semantic_norm.get(chunk_id, 0.0)
            b = bm25_norm.get(chunk_id, 0.0)
            fused_scores[chunk_id] = self.alpha * s + (1 - self.alpha) * b

        fused_ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        candidates = [chunk_lookup[cid] for cid, _ in fused_ranked]

        # 4. Optional cross-encoder reranking on the fused candidate set
        if self.reranker is not None and candidates:
            return self.reranker.rerank(query, candidates, top_k=top_k_final)

        # Fallback: just take top fused candidates with their fused score
        return [(chunk_lookup[cid], score) for cid, score in fused_ranked[:top_k_final]]
