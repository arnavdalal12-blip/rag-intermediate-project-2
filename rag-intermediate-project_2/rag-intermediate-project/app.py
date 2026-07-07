"""
Streamlit UI for the RAG pipeline.

Run with:
    streamlit run app.py
"""
import streamlit as st
from config import CONFIG
from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="RAG Demo", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner=False)
def get_pipeline():
    pipeline = RAGPipeline(CONFIG)
    try:
        pipeline.load_index()
    except FileNotFoundError:
        pipeline.ingest()
    return pipeline


st.title("🔎 Intermediate RAG Demo")
st.caption("Hybrid retrieval (semantic + BM25) with cross-encoder reranking, powered by Claude.")

with st.sidebar:
    st.header("Index")
    if st.button("Rebuild index from data/sample_docs"):
        with st.spinner("Ingesting documents..."):
            pipeline = RAGPipeline(CONFIG)
            pipeline.ingest()
        st.success("Index rebuilt.")
        st.cache_resource.clear()

    st.header("Settings")
    st.write(f"Embedding model: `{CONFIG.embedding_model}`")
    st.write(f"Reranker: `{CONFIG.reranker_model}`")
    st.write(f"Generation model: `{CONFIG.generation_model}`")

question = st.text_input("Ask a question about the ingested documents:")

if question:
    pipeline = get_pipeline()
    with st.spinner("Retrieving and generating answer..."):
        answer, ranked_chunks = pipeline.query(question)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Retrieved sources")
    for i, (chunk, score) in enumerate(ranked_chunks, start=1):
        with st.expander(f"[{i}] {chunk.metadata.get('filename', chunk.source)} — score {score:.3f}"):
            st.write(chunk.text)
