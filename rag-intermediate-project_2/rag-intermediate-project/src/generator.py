"""
Calls the Google Gemini API (free tier) to generate a grounded answer
from retrieved chunks.

Gemini is used here instead of a paid API so this project can run
completely free — get a key at https://aistudio.google.com/apikey
(no credit card required for the free tier).
"""
import requests
from typing import List, Tuple

from src.chunking import Chunk


def build_context_block(ranked_chunks: List[Tuple[Chunk, float]]) -> str:
    blocks = []
    for i, (chunk, score) in enumerate(ranked_chunks, start=1):
        blocks.append(
            f"[source: {chunk.metadata.get('filename', chunk.source)} | chunk {i} | score {score:.3f}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


class Generator:
    def __init__(self, api_key: str, model: str, system_prompt: str, max_tokens: int = 1024, temperature: float = 0.2):
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your free key "
                "from https://aistudio.google.com/apikey"
            )
        self.api_key = api_key
        self.model = model or "gemini-2.0-flash"
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )

    def generate(self, query: str, ranked_chunks: List[Tuple[Chunk, float]]) -> str:
        context = build_context_block(ranked_chunks)

        user_message = (
            f"{self.system_prompt}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer using only the context above."
        )

        payload = {
            "contents": [{"parts": [{"text": user_message}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }

        response = requests.post(self.url, json=payload, timeout=60)

        if response.status_code != 200:
            raise RuntimeError(
                f"Gemini API error ({response.status_code}): {response.text}"
            )

        data = response.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            return f"No answer returned. Raw response: {data}"
