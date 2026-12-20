"""Embedding providers: turn text into vectors so we can search by meaning.

Three providers sit behind one small interface (`EmbeddingProvider`):
  * offline - a local hashing method, no model, no key, no download (default)
  * ollama  - a local Ollama embedding model (free)
  * gemini  - Google's embedding REST API (free tier, needs a key)

To add a new provider: subclass EmbeddingProvider, then add it to
`build_embedding_provider` at the bottom.

This file also holds the shared text helpers (`tokenize`, `content_terms`)
because the offline embedder and the retrieval code use the same word rules.
"""

from __future__ import annotations

import math
import re
import zlib
from abc import ABC, abstractmethod
from collections import Counter
from typing import Optional

from backend.config import Settings
from backend.errors import ProviderError
from backend.models import Usage
from backend.services.http_client import post_json

# --------------------------------------------------------------------------
# Text helpers shared by embeddings, retrieval and the offline answer builder
# --------------------------------------------------------------------------

STOPWORDS = frozenset(
    """a an the of in on at to for from by with and or but if as is are was were be been being
    it its this that these those there their they them he she we you your our i me my
    do does did done has have had having will would can could should may might
    what which who whom whose when where why how many much any some all each every both
    than then so such per also about into over under between during after before
    not no yes tell give show please find""".split()
)

_NUMBER_COMMAS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _stem(word: str) -> str:
    """Very light stemming so 'sales'/'sale' and 'incidents'/'incident' match."""
    if word.isdigit() or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers. '1,450.5' becomes '1450.5'. Stop words are kept."""
    text = _NUMBER_COMMAS.sub("", text.lower().replace("\u2019", "'"))
    text = text.replace("'s ", " ").replace("'s.", " ").replace("'s?", " ")  # drop possessives: "CEO's" -> "ceo"
    # One-letter words ("s", "a") carry no meaning; digits like "5" are kept.
    return [_stem(t) for t in _TOKEN.findall(text) if len(t) > 1 or t.isdigit()]


def content_terms(text: str) -> list[str]:
    """Tokens without stop words (the words that carry meaning)."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()[:40] or "x"


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------


class EmbeddingProvider(ABC):
    """Anything that can turn texts into vectors."""

    name: str = "base"
    is_remote: bool = False  # True when text leaves this process (used for cost estimates)

    def __init__(self, model: str) -> None:
        self.model = model
        self.usage = Usage()

    @property
    def collection_key(self) -> str:
        """Vectors from different providers/models must never be mixed."""
        return f"{self.name}_{slugify(self.model)}"

    def check_config(self) -> Optional[str]:
        """Return a human-readable problem, or None when the setup looks fine."""
        return None

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vectors for the items we store."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Vector for the user's question."""


# --------------------------------------------------------------------------
# Offline provider (default)
# --------------------------------------------------------------------------


class OfflineEmbedder(EmbeddingProvider):
    """Hashing bag-of-words vectors. Needs no model, no key and no download.

    Each word (and each pair of neighbouring words) is hashed to one of `dim`
    slots; the count is damped with 1+log(tf) and the vector is L2-normalised,
    so cosine similarity works. There is deliberately no IDF table: stored
    vectors must not change when more documents are added later.
    It matches words, not meaning - 'revenue' will not match 'sales'.
    """

    name = "offline"
    is_remote = False

    def __init__(self, model: str = "hashing-v1", dim: int = 4096) -> None:
        super().__init__(model)
        self.dim = dim

    def _vectorize(self, text: str) -> list[float]:
        terms = content_terms(text)
        features: Counter[str] = Counter(terms)
        for first, second in zip(terms, terms[1:]):
            features[f"{first}_{second}"] += 0.5  # word pairs count half
        vector = [0.0] * self.dim
        for feature, count in features.items():
            raw = zlib.crc32(feature.encode("utf-8"))
            slot = raw % self.dim
            sign = 1.0 if (zlib.crc32(b"s" + feature.encode("utf-8")) & 1) else -1.0
            weight = 1.0 + math.log(max(count, 1.0)) if count >= 1 else count
            vector[slot] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.usage.record(sum(len(t) for t in texts))
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.usage.record(len(text))
        return self._vectorize(text)


# --------------------------------------------------------------------------
# Ollama provider
# --------------------------------------------------------------------------


class OllamaEmbedder(EmbeddingProvider):
    """Local Ollama server. Run `ollama pull <model>` once first."""

    name = "ollama"
    is_remote = False  # runs on your own computer, so no money is spent

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        super().__init__(model)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _embed(self, texts: list[str]) -> list[list[float]]:
        self.usage.record(sum(len(t) for t in texts))
        data = post_json(
            f"{self.base_url}/api/embed",
            {"model": self.model, "input": texts},
            service="Ollama",
            timeout=self.timeout,
            connect_hint=(
                f"Is Ollama running at {self.base_url}? Start it with 'ollama serve' "
                f"(or open the Ollama app) and run 'ollama pull {self.model}'."
            ),
        )
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ProviderError("Ollama returned embeddings in an unexpected format.")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


# --------------------------------------------------------------------------
# Gemini provider
# --------------------------------------------------------------------------

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiEmbedder(EmbeddingProvider):
    """Google Gemini embeddings over REST (free tier, needs GEMINI_API_KEY)."""

    name = "gemini"
    is_remote = True
    batch_size = 50

    def __init__(self, model: str, api_key: str, timeout: float) -> None:
        super().__init__(model)
        self.api_key = api_key.strip()
        self.timeout = timeout

    def check_config(self) -> Optional[str]:
        if not self.api_key:
            return "EMBEDDING_PROVIDER is 'gemini' but GEMINI_API_KEY is empty. Add your key to .env."
        return None

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        problem = self.check_config()
        if problem:
            raise ProviderError(problem)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            self.usage.record(sum(len(t) for t in batch))
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.model}",
                        "content": {"parts": [{"text": text}]},
                        "taskType": task,
                    }
                    for text in batch
                ]
            }
            data = post_json(
                f"{GEMINI_BASE}/models/{self.model}:batchEmbedContents",
                payload,
                service="Gemini",
                timeout=self.timeout,
                headers={"x-goog-api-key": self.api_key},
                connect_hint="Check your internet connection.",
            )
            items = data.get("embeddings")
            if not isinstance(items, list) or len(items) != len(batch):
                raise ProviderError("Gemini returned embeddings in an unexpected format.")
            vectors.extend(item.get("values", []) for item in items)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create the provider chosen by EMBEDDING_PROVIDER."""
    model = settings.resolved_embedding_model
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(model, settings.ollama_base_url, settings.embedding_timeout_seconds)
    if settings.embedding_provider == "gemini":
        return GeminiEmbedder(model, settings.gemini_api_key, settings.embedding_timeout_seconds)
    return OfflineEmbedder(model)
