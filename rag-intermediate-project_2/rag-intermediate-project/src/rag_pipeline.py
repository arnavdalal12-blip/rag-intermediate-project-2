"""
Orchestrates the full RAG flow:
  ingest -> chunk -> embed -> index -> (query) -> retrieve -> rerank -> generate
"""
from pathlib import Path
from typing import List, Tuple

from config import Config
from src.document_loader import load_documents
from src.chunking import chunk_documents, Chunk
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.bm25_search import BM25Search
from src.reranker import Reranker
from src.retriever import HybridRetriever
from src.generator import Generator


class RAGPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.embedding_model = EmbeddingModel(config.embedding_model)
        self.vector_store: VectorStore = None
        self.bm25: BM25Search = None
        self.retriever: HybridRetriever = None
        self.generator = Generator(
            api_key=config.gemini_api_key,
            model=config.generation_model,
            system_prompt=config.system_prompt,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
        )

    # ---------- Ingestion ----------

    def ingest(self, data_dir: str = None, persist: bool = True):
        data_dir = data_dir or self.config.data_dir
        docs = load_documents(data_dir)
        if not docs:
            raise ValueError(f"No documents found in {data_dir}")

        chunks: List[Chunk] = chunk_documents(
            docs, chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap
        )

        embeddings = self.embedding_model.embed([c.text for c in chunks])

        self.vector_store = VectorStore(dimension=self.embedding_model.dimension)
        self.vector_store.add(embeddings, chunks)
        self.bm25 = BM25Search(chunks)

        self._build_retriever()

        if persist:
            self.vector_store.save(self.config.storage_dir)

        print(f"Ingested {len(docs)} documents -> {len(chunks)} chunks.")
        return chunks

    def load_index(self, storage_dir: str = None):
        storage_dir = storage_dir or self.config.storage_dir
        if not Path(storage_dir).exists():
            raise FileNotFoundError(
                f"No index found at {storage_dir}. Run ingest() first."
            )
        self.vector_store = VectorStore.load(storage_dir)
        self.bm25 = BM25Search(self.vector_store.chunks)
        self._build_retriever()

    def _build_retriever(self):
        reranker = Reranker(self.config.reranker_model) if self.config.use_reranker else None
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25=self.bm25,
            embedding_model=self.embedding_model,
            reranker=reranker,
            alpha=self.config.hybrid_alpha,
        )

    # ---------- Querying ----------

    def query(self, question: str) -> Tuple[str, List[Tuple[Chunk, float]]]:
        if self.retriever is None:
            raise RuntimeError("Pipeline not ready. Call ingest() or load_index() first.")

        ranked_chunks = self.retriever.retrieve(
            question,
            top_k_semantic=self.config.top_k_semantic,
            top_k_bm25=self.config.top_k_bm25,
            top_k_final=self.config.top_k_final,
        )
        answer = self.generator.generate(question, ranked_chunks)
        return answer, ranked_chunks
