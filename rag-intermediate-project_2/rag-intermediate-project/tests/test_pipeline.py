"""
Basic unit tests for chunking and retrieval components.
Run with: pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.document_loader import Document
from src.chunking import chunk_document, chunk_documents
from src.bm25_search import BM25Search


def make_doc(text: str, doc_id: str = "test_doc") -> Document:
    return Document(id=doc_id, text=text, source=f"{doc_id}.txt", metadata={"filename": f"{doc_id}.txt"})


def test_chunking_respects_size_roughly():
    long_text = "This is a sentence. " * 200
    doc = make_doc(long_text)
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    for c in chunks:
        # allow some slack since we split on sentence boundaries, not hard cuts
        assert len(c.text) <= 260


def test_chunking_preserves_all_text_content():
    doc = make_doc("Alpha beta gamma. Delta epsilon zeta.")
    chunks = chunk_document(doc, chunk_size=1000, chunk_overlap=0)
    assert len(chunks) == 1
    assert chunks[0].text.strip() == doc.text.strip()


def test_chunk_ids_are_unique():
    docs = [make_doc("Some text here. " * 50, doc_id="doc1"), make_doc("Other text. " * 50, doc_id="doc2")]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=10)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_bm25_finds_keyword_match():
    docs = [
        make_doc("The refund policy allows cancellations within 14 days.", doc_id="policy"),
        make_doc("Our office is located in Austin, Texas.", doc_id="office"),
    ]
    chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=0)
    bm25 = BM25Search(chunks)
    results = bm25.search("refund policy", top_k=2)
    assert len(results) > 0
    assert "policy" in results[0][0].id


if __name__ == "__main__":
    test_chunking_respects_size_roughly()
    test_chunking_preserves_all_text_content()
    test_chunk_ids_are_unique()
    test_bm25_finds_keyword_match()
    print("All tests passed.")
