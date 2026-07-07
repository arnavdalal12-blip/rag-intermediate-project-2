"""
Command-line interface for the RAG pipeline.

Usage:
    python cli.py ingest                 # build the index from data/sample_docs
    python cli.py ask "your question"    # ask a question against the existing index
    python cli.py chat                   # interactive chat loop
"""
import sys
from config import CONFIG
from src.rag_pipeline import RAGPipeline


def print_sources(ranked_chunks):
    print("\nSources used:")
    for i, (chunk, score) in enumerate(ranked_chunks, start=1):
        preview = chunk.text[:120].replace("\n", " ")
        print(f"  [{i}] {chunk.metadata.get('filename', chunk.source)} (score={score:.3f}): {preview}...")


def cmd_ingest():
    pipeline = RAGPipeline(CONFIG)
    pipeline.ingest()
    print(f"Index saved to '{CONFIG.storage_dir}/'.")


def cmd_ask(question: str):
    pipeline = RAGPipeline(CONFIG)
    pipeline.load_index()
    answer, ranked_chunks = pipeline.query(question)
    print(f"\nQ: {question}\n\nA: {answer}")
    print_sources(ranked_chunks)


def cmd_chat():
    pipeline = RAGPipeline(CONFIG)
    pipeline.load_index()
    print("RAG chat ready. Type 'exit' to quit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer, ranked_chunks = pipeline.query(question)
        print(f"\nAssistant: {answer}\n")
        print_sources(ranked_chunks)
        print()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1]
    if command == "ingest":
        cmd_ingest()
    elif command == "ask":
        if len(sys.argv) < 3:
            print("Usage: python cli.py ask \"your question\"")
            return
        cmd_ask(sys.argv[2])
    elif command == "chat":
        cmd_chat()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
