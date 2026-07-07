"""
Lightweight retrieval evaluation.

Define a small labeled set of (question, expected_source_filename) pairs and
measure whether the retriever surfaces the right document in its top-k
results. This is a simplified proxy for retrieval recall — good enough to
sanity-check changes to chunking/retrieval settings without a full eval
framework.

Usage:
    python evaluate.py
"""
from config import CONFIG
from src.rag_pipeline import RAGPipeline

# Edit this list to match your own documents/questions.
EVAL_SET = [
    {"question": "What is the refund policy?", "expected_source": "policies.txt"},
    {"question": "How do I reset my password?", "expected_source": "faq.txt"},
    {"question": "What are the office hours?", "expected_source": "company_info.txt"},
]


def evaluate(pipeline: RAGPipeline, eval_set, k: int = 4):
    hits = 0
    for item in eval_set:
        ranked_chunks = pipeline.retriever.retrieve(
            item["question"],
            top_k_semantic=CONFIG.top_k_semantic,
            top_k_bm25=CONFIG.top_k_bm25,
            top_k_final=k,
        )
        retrieved_sources = {c.metadata.get("filename") for c, _ in ranked_chunks}
        hit = item["expected_source"] in retrieved_sources
        hits += int(hit)
        status = "PASS" if hit else "FAIL"
        print(f"[{status}] '{item['question']}' -> expected {item['expected_source']}, got {retrieved_sources}")

    recall_at_k = hits / len(eval_set)
    print(f"\nRecall@{k}: {recall_at_k:.2%} ({hits}/{len(eval_set)})")
    return recall_at_k


if __name__ == "__main__":
    pipeline = RAGPipeline(CONFIG)
    try:
        pipeline.load_index()
    except FileNotFoundError:
        pipeline.ingest()
    evaluate(pipeline, EVAL_SET, k=CONFIG.top_k_final)
