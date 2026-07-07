"""
Cross-encoder reranker: scores (query, chunk) pairs jointly for much higher
precision than the bi-encoder similarity used in first-pass retrieval.
Applied to the small candidate set returned by hybrid search.
"""
from typing import List, Tuple
from sentence_transformers import CrossEncoder

from src.chunking import Chunk


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Chunk], top_k: int = 4) -> List[Tuple[Chunk, float]]:
        if not candidates:
            return []
        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k]]
