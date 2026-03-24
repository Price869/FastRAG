from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.config import settings
from app.embedding_service import get_embeddings


def _index_file() -> Path:
    return settings.faiss_dir / "index.faiss"


def load_store() -> FAISS | None:
    if not _index_file().is_file():
        return None
    return FAISS.load_local(
        str(settings.faiss_dir),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def add_documents(chunks: list[Document]) -> None:
    if not chunks:
        return
    settings.faiss_dir.mkdir(parents=True, exist_ok=True)
    emb = get_embeddings()
    existing = load_store()
    if existing is None:
        store = FAISS.from_documents(chunks, emb)
    else:
        store = existing
        store.add_documents(chunks)
    store.save_local(str(settings.faiss_dir))


def similarity_search(query: str, k: int | None = None) -> list[Document]:
    k = k or settings.retrieve_top_k
    store = load_store()
    if store is None:
        return []
    return store.similarity_search(query, k=k)


def persist_registry_entry(meta: dict[str, Any]) -> None:
    settings.fastag_data_dir.mkdir(parents=True, exist_ok=True)
    reg_path = settings.fastag_data_dir / "documents.jsonl"
    with reg_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
