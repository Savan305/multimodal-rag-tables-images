"""ChromaDB wrapper (persistent vector search).

We always give Chroma our own vectors, so it never downloads an embedding
model. One collection is used per embedding provider+model, because vectors
from different models cannot be compared.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

log = logging.getLogger(__name__)


@dataclass
class VectorHit:
    vector_id: str
    score: float  # cosine similarity, 1.0 = identical direction
    metadata: dict[str, Any]
    text: str


def _collection_name(key: str) -> str:
    """Chroma names: 3-63 chars, letters/digits/._- and must start and end with a letter or digit."""
    name = "mm_" + re.sub(r"[^a-zA-Z0-9._-]", "-", key)
    return name[:60].rstrip("._-") or "mm_default"


class VectorStore:
    """Small, easy-to-read facade over ChromaDB."""

    def __init__(self, persist_dir: Path) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )

    def _collection(self, key: str):
        return self._client.get_or_create_collection(
            name=_collection_name(key), embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        key: str,
        ids: list[str],
        vectors: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self._collection(key).add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)

    def query(
        self, key: str, vector: list[float], top_k: int, document_id: Optional[str] = None
    ) -> list[VectorHit]:
        collection = self._collection(key)
        total = collection.count()
        if total == 0:
            return []
        where = {"document_id": document_id} if document_id else None
        try:
            result = collection.query(
                query_embeddings=[vector], n_results=min(top_k, total), where=where,
                include=["metadatas", "documents", "distances"],
            )
        except Exception as exc:  # e.g. vector size does not match the stored vectors
            log.error("Vector search failed: %s", exc)
            raise
        hits: list[VectorHit] = []
        for vid, meta, text, dist in zip(
            result["ids"][0], result["metadatas"][0], result["documents"][0], result["distances"][0]
        ):
            hits.append(VectorHit(vid, 1.0 - float(dist), dict(meta or {}), text or ""))
        return hits

    def count(self, key: str) -> int:
        return self._collection(key).count()

    def delete_document(self, document_id: str) -> None:
        """Remove a document's vectors from every collection."""
        for collection in self._client.list_collections():
            name = collection if isinstance(collection, str) else collection.name
            self._client.get_collection(name).delete(where={"document_id": document_id})
