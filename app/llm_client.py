from __future__ import annotations

from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.config import settings


def _chat(streaming: bool) -> ChatOpenAI:
    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY 未设置。请配置 .env（DashScope 或其它 OpenAI 兼容服务）。"
        )
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.2,
        streaming=streaming,
    )


@lru_cache(maxsize=1)
def get_chat_model_streaming() -> ChatOpenAI:
    return _chat(streaming=True)


@lru_cache(maxsize=1)
def get_chat_model_blocking() -> ChatOpenAI:
    return _chat(streaming=False)
