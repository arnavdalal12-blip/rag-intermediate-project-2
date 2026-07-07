"""
Keyword-based retrieval using BM25 (rank_bm25).
Complements dense/semantic search: catches exact term matches
(names, codes, acronyms) that embeddings sometimes miss.
"""
import re
from typing import List, Tuple
from rank_bm25 import BM25Okapi

from src.chunking import Chunk


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Search:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        tokenized_corpus = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked_indices if scores[i] > 0]
