from __future__ import annotations

import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings
from app.vectorstore_faiss import add_documents, persist_registry_entry


def new_doc_id() -> str:
    return str(uuid.uuid4())


def split_to_chunks(text: str, source_name: str, doc_id: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
    )
    parts = splitter.split_text(text)
    out: list[Document] = []
    for i, p in enumerate(parts):
        cid = f"{doc_id}:{i}"
        out.append(
            Document(
                page_content=p,
                metadata={
                    "source": source_name,
                    "doc_id": doc_id,
                    "chunk_id": cid,
                    "chunk_index": i,
                },
            )
        )
    return out


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    texts: list[str] = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            texts.append(t)
    return "\n\n".join(texts)


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def extract_text(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        return read_pdf(path)
    return read_text_file(path)


def ingest_file(stored_path: Path, original_name: str, doc_id: str) -> int:
    text = extract_text(stored_path)
    chunks = split_to_chunks(text, original_name, doc_id)
    add_documents(chunks)
    persist_registry_entry(
        {
            "doc_id": doc_id,
            "source": original_name,
            "stored_path": str(stored_path),
            "num_chunks": len(chunks),
        }
    )
    return len(chunks)
