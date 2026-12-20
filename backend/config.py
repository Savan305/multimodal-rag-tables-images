"""Backend settings.

All settings come from environment variables or from a `.env` file in the
folder where the server is started. Nothing secret is hard-coded here.
See `.env.example` for the main names. A few advanced tuning values (timeouts,
retrieval thresholds) are listed at the bottom of the class; they have safe
defaults and are documented in the README.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["offline", "ollama", "gemini"]

# Default model names used when the matching variable in .env is left empty.
DEFAULT_LLM_MODELS = {"ollama": "llama3.2", "gemini": "gemini-2.5-flash", "offline": ""}
DEFAULT_EMBEDDING_MODELS = {
    "ollama": "nomic-embed-text",
    "gemini": "gemini-embedding-001",
    "offline": "hashing-v1",
}
# Minimum similarity for an item to count as "relevant". Below this the
# backend answers found=false without calling the LLM. The offline value was
# chosen with the sample documents; the other two are untested starting points
# (override with MIN_RETRIEVAL_SCORE in .env).
DEFAULT_MIN_SCORES = {"offline": 0.12, "ollama": 0.45, "gemini": 0.50}


class Settings(BaseSettings):
    """Typed settings object. Field name `llm_provider` reads `LLM_PROVIDER`."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # --- providers -------------------------------------------------------
    llm_provider: Provider = "offline"
    llm_model: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_vision_model: str = ""
    embedding_provider: Provider = "offline"
    embedding_model: str = ""

    # --- server ----------------------------------------------------------
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    backend_url: str = "http://127.0.0.1:8000"

    # --- storage ---------------------------------------------------------
    data_dir: str = "data"
    chroma_persist_dir: str = ""  # empty means "<DATA_DIR>/chroma"
    tesseract_cmd: str = ""  # empty means "look on PATH / default Windows folder"
    max_upload_mb: int = 50

    # --- advanced tuning (optional) ---------------------------------------
    llm_timeout_seconds: float = 120.0
    embedding_timeout_seconds: float = 60.0
    max_parse_seconds: int = 300  # stop parsing a huge PDF after this long
    max_images_per_document: int = 100  # caps vision-model calls per upload
    top_k: int = 8  # how many items to fetch from the vector store
    max_context_items: int = 3  # how many items are handed to the LLM
    min_retrieval_score: Optional[float] = None  # None = provider default
    cors_origins: list[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]

    @field_validator("llm_provider", "embedding_provider", mode="before")
    @classmethod
    def _clean_provider(cls, value: object) -> object:
        """Accept 'Ollama ', 'GEMINI' or an empty value (= offline)."""
        if value is None:
            return "offline"
        text = str(value).strip().lower()
        return text or "offline"

    @field_validator("min_retrieval_score", mode="before")
    @classmethod
    def _empty_score_is_none(cls, value: object) -> object:
        return None if value in ("", None) else value

    # --- helpers ---------------------------------------------------------
    @property
    def data_path(self) -> Path:
        return Path(self.data_dir).expanduser().resolve()

    @property
    def chroma_path(self) -> Path:
        if self.chroma_persist_dir.strip():
            return Path(self.chroma_persist_dir).expanduser().resolve()
        return self.data_path / "chroma"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb) * 1024 * 1024

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model.strip() or DEFAULT_LLM_MODELS[self.llm_provider]

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model.strip() or DEFAULT_EMBEDDING_MODELS[self.embedding_provider]

    @property
    def resolved_min_score(self) -> float:
        if self.min_retrieval_score is not None:
            return float(self.min_retrieval_score)
        return DEFAULT_MIN_SCORES[self.embedding_provider]


def load_settings() -> Settings:
    """Read settings and turn validation errors into a readable message."""
    try:
        return Settings()
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']).upper()}: {err['msg']}" for err in exc.errors()
        )
        raise SystemExit(
            f"Invalid settings in your environment or .env file -> {problems}. "
            "Check the names and values against .env.example."
        ) from exc
