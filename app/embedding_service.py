from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from langchain_community.embeddings import HuggingFaceEmbeddings

from app.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    emb = get_embeddings()
    return emb.embed_documents(list(texts))


def embed_query(text: str) -> list[float]:
    emb = get_embeddings()
    return emb.embed_query(text)
