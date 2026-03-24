from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Required: always read from .env (or process env), no hard-coded fallback.
    openai_api_key: str = Field(..., min_length=1)
    openai_base_url: str = Field(..., min_length=1)
    llm_model: str = Field(..., min_length=1)

    embedding_model: str = Field(..., min_length=1)
    fastag_data_dir: Path = Field(...)

    # Upload limits
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MiB
    allowed_extensions: frozenset[str] = frozenset({".pdf", ".txt", ".md"})

    # RAG
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieve_top_k: int = 5

    @property
    def uploads_dir(self) -> Path:
        return self.fastag_data_dir / "uploads"

    @property
    def faiss_dir(self) -> Path:
        return self.fastag_data_dir / "faiss"


settings = Settings()
