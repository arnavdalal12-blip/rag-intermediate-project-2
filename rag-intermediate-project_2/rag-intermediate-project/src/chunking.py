"""
Splits documents into overlapping chunks.

Uses a recursive, separator-aware strategy: it tries to split on paragraph
breaks first, then sentences, then falls back to a hard character split.
This keeps chunks semantically coherent instead of cutting mid-sentence.
"""
import re
from dataclasses import dataclass
from typing import List
from src.document_loader import Document


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    metadata: dict


_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split_on_separator(text: str, separator: str) -> List[str]:
    if separator == "":
        return list(text)
    return text.split(separator)


def _recursive_split(text: str, chunk_size: int, separators: List[str]) -> List[str]:
    """Recursively split `text` trying each separator until pieces fit chunk_size."""
    if len(text) <= chunk_size:
        return [text]

    if not separators:
        # Hard fallback: fixed-size slicing
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, remaining_seps = separators[0], separators[1:]
    pieces = _split_on_separator(text, sep)

    chunks: List[str] = []
    current = ""
    for piece in pieces:
        candidate = (current + sep + piece) if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(piece) > chunk_size:
                # piece itself too big, recurse further with next separators
                chunks.extend(_recursive_split(piece, chunk_size, remaining_seps))
                current = ""
            else:
                current = piece
    if current:
        chunks.append(current)

    return chunks


def _add_overlap(chunks: List[str], overlap: int) -> List[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    overlapped = [chunks[0]]
    for i in range(1, len(chunks)):
        tail = overlapped[i - 1][-overlap:]
        overlapped.append((tail + " " + chunks[i]).strip())
    return overlapped


def chunk_document(doc: Document, chunk_size: int = 500, chunk_overlap: int = 100) -> List[Chunk]:
    clean_text = re.sub(r"[ \t]+", " ", doc.text).strip()
    raw_chunks = _recursive_split(clean_text, chunk_size, _SEPARATORS)
    raw_chunks = [c.strip() for c in raw_chunks if c.strip()]
    raw_chunks = _add_overlap(raw_chunks, chunk_overlap)

    chunks = []
    for i, text in enumerate(raw_chunks):
        chunks.append(
            Chunk(
                id=f"{doc.id}::chunk_{i}",
                text=text,
                source=doc.source,
                metadata={**doc.metadata, "chunk_index": i},
            )
        )
    return chunks


def chunk_documents(docs: List[Document], chunk_size: int = 500, chunk_overlap: int = 100) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return all_chunks
