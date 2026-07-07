"""
FAISS-backed vector store with save/load support.
Stores raw chunk metadata alongside vectors so we can map search hits back
to their original text.
"""
import json
import pickle
from pathlib import Path
from typing import List, Tuple
import numpy as np
import faiss

from src.chunking import Chunk


class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        # Inner product on normalized vectors == cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: List[Chunk] = []

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]):
        assert embeddings.shape[0] == len(chunks), "Embeddings/chunks length mismatch"
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        query_embedding = query_embedding.reshape(1, -1)
        scores, indices = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self, storage_dir: str):
        Path(storage_dir).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(Path(storage_dir) / "index.faiss"))
        with open(Path(storage_dir) / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(Path(storage_dir) / "meta.json", "w") as f:
            json.dump({"dimension": self.dimension, "count": len(self.chunks)}, f)

    @classmethod
    def load(cls, storage_dir: str) -> "VectorStore":
        with open(Path(storage_dir) / "meta.json") as f:
            meta = json.load(f)
        store = cls(dimension=meta["dimension"])
        store.index = faiss.read_index(str(Path(storage_dir) / "index.faiss"))
        with open(Path(storage_dir) / "chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        return store
