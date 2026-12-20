"""Find the stored items that best match a question.

Steps: embed the question -> ask the vector store for the closest items ->
look up each original in the metadata database -> drop weak matches.

If nothing is similar enough, an EMPTY list comes back. The pipeline then
answers found=false without calling the LLM.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from backend.config import Settings
from backend.database.vector_store import VectorStore
from backend.rag.embeddings import EmbeddingProvider, content_terms
from backend.storage import ItemRecord, Storage

log = logging.getLogger(__name__)

# Offline mode only: share of the question's important words that must appear in the item.
# (Word-matching vectors cannot tell "net profit 2019" from "net profit 2023" without this check.)
OFFLINE_MIN_COVERAGE = 0.5
OFFLINE_COVERAGE_WEIGHT = 0.3  # how much word coverage adds to the ranking score
RELATIVE_CUTOFF = 0.75  # keep items scoring at least 75% of the best item
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


@dataclass
class RetrievedItem:
    record: ItemRecord
    document_name: str
    score: float  # similarity from the vector store (cosine)
    rank_score: float  # score used for ordering


def missing_year(question: str, text: str) -> bool:
    """True when the question names a year (like 2019) that the item never mentions.

    Offline mode only: a year is an exact condition ("net profit in 2019"), and word-matching
    vectors cannot see that the table only has 2022 and 2023.
    """
    return any(year not in text for year in _YEAR.findall(question))


def coverage(question: str, text: str) -> float:
    """Share of the question's meaningful words that also appear in `text` (0.0 to 1.0)."""
    wanted = set(content_terms(question))
    if not wanted:
        return 0.0
    return len(wanted & set(content_terms(text))) / len(wanted)


class Retriever:
    def __init__(
        self, settings: Settings, storage: Storage, vectors: VectorStore, embedder: EmbeddingProvider
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.vectors = vectors
        self.embedder = embedder

    def search(self, question: str, document_id: Optional[str] = None) -> list[RetrievedItem]:
        """Best items for a question, best first; [] when nothing is relevant enough."""
        query_vector = self.embedder.embed_query(question)
        hits = self.vectors.query(self.embedder.collection_key, query_vector, self.settings.top_k, document_id)
        offline = self.embedder.name == "offline"
        best: dict[tuple[str, str], RetrievedItem] = {}
        for hit in hits:
            meta = hit.metadata
            record = self.storage.get_item(meta.get("document_id", ""), meta.get("item_id", ""), int(meta.get("part", 0)))
            if record is None:
                continue
            rank = hit.score
            if offline:
                cov = coverage(question, f"{record.embed_text} {record.content}")
                if cov < OFFLINE_MIN_COVERAGE or missing_year(question, f"{record.embed_text} {record.content}"):
                    continue
                rank += OFFLINE_COVERAGE_WEIGHT * cov
            item = RetrievedItem(record, meta.get("document_name", ""), hit.score, rank)
            key = (record.document_id, record.item_id)  # several parts of one table count once
            if key not in best or item.rank_score > best[key].rank_score:
                best[key] = item

        ranked = sorted(best.values(), key=lambda r: r.rank_score, reverse=True)
        ranked = [r for r in ranked if r.score >= self.settings.resolved_min_score]
        if not ranked:
            return []
        top = ranked[0].rank_score
        return [r for r in ranked if r.rank_score >= RELATIVE_CUTOFF * top]
