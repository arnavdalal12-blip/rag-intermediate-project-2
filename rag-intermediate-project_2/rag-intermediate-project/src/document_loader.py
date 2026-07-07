"""
Loads documents from disk (.txt, .md, .pdf) into a common Document format.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List
from pypdf import PdfReader


@dataclass
class Document:
    id: str
    text: str
    source: str
    metadata: dict


def _load_txt_or_md(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_documents(data_dir: str) -> List[Document]:
    """
    Walk `data_dir` and load every supported file into a Document.
    Supported extensions: .txt, .md, .pdf
    """
    supported = {".txt": _load_txt_or_md, ".md": _load_txt_or_md, ".pdf": _load_pdf}
    docs: List[Document] = []

    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in supported and path.is_file():
            loader_fn = supported[path.suffix.lower()]
            text = loader_fn(path).strip()
            if not text:
                continue
            docs.append(
                Document(
                    id=path.stem,
                    text=text,
                    source=str(path),
                    metadata={"filename": path.name, "extension": path.suffix},
                )
            )
    return docs
