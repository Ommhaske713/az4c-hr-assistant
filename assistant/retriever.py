"""Hybrid (BM25 + TF-IDF) retriever for handbook section chunks."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunker import Chunk

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "how", "i", "if", "in", "is", "it", "many", "me",
    "much", "my", "of", "on", "or", "our", "per", "so", "than", "that", "the",
    "their", "there", "these", "this", "to", "us", "was", "we", "what", "when",
    "where", "which", "who", "will", "with", "would", "you", "your",
})

_COMMA_IN_NUM_RE = re.compile(r"(?<=\d),(?=\d)")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")


def normalize_text(text: str) -> str:
    """Lowercase, strip currency symbols, and normalize comma-formatted numbers."""
    cleaned = text.lower().replace("₹", " ")
    cleaned = _COMMA_IN_NUM_RE.sub("", cleaned)
    return cleaned


def tokenize(text: str) -> list[str]:
    """Tokenize normalized text, dropping common filler stopwords."""
    tokens = _TOKEN_RE.findall(normalize_text(text))
    return [t for t in tokens if t not in STOPWORDS]


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved handbook chunk paired with its relevance scores."""

    chunk: Chunk
    score: float
    bm25_score: float
    tfidf_score: float


class HandbookRetriever:
    """Indexes active handbook chunks for BM25, TF-IDF, and Hybrid search."""

    def __init__(self, chunks: list[Chunk], include_superseded: bool = False) -> None:
        self.chunks = [
            c for c in chunks if include_superseded or not c.is_superseded
        ]
        # Repeat section title 3x so heading terms carry stronger weight in BM25
        self._docs_text = [
            f"{c.section} {c.section} {c.section} {c.chapter}\n{c.text}"
            for c in self.chunks
        ]
        self._tokenized_docs = [tokenize(doc) for doc in self._docs_text]
        self._bm25 = BM25Okapi(self._tokenized_docs)

        self._vectorizer = TfidfVectorizer(
            preprocessor=normalize_text,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(self._docs_text)

    def _score_all(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        q_tokens = tokenize(query)
        bm25_raw = (
            np.asarray(self._bm25.get_scores(q_tokens), dtype=float)
            if q_tokens
            else np.zeros(len(self.chunks), dtype=float)
        )
        q_vec = self._vectorizer.transform([query])
        tfidf_raw = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        return bm25_raw, tfidf_raw

    def search(
        self, query: str, top_k: int = 5, mode: str = "hybrid"
    ) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by 'bm25', 'tfidf', or 'hybrid'."""
        if not self.chunks:
            return []

        bm25_raw, tfidf_raw = self._score_all(query)
        bm25_max = float(bm25_raw.max()) if bm25_raw.size else 0.0
        tfidf_max = float(tfidf_raw.max()) if tfidf_raw.size else 0.0

        bm25_norm = bm25_raw / bm25_max if bm25_max > 0 else bm25_raw
        tfidf_norm = tfidf_raw / tfidf_max if tfidf_max > 0 else tfidf_raw

        if mode == "bm25":
            combined = bm25_raw
        elif mode == "tfidf":
            combined = tfidf_raw
        elif mode == "hybrid":
            # Blend normalized BM25 + TF-IDF, scaled by raw signal strength so
            # out-of-domain queries still have a low absolute score.
            raw_gate = min(1.0, (bm25_max / 8.0) * 0.5 + (tfidf_max / 0.25) * 0.5)
            combined = (0.55 * bm25_norm + 0.45 * tfidf_norm) * raw_gate
        else:
            raise ValueError(f"Unknown retrieval mode: {mode!r}")

        top_indices = np.argsort(combined)[::-1][:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[i],
                score=float(combined[i]),
                bm25_score=float(bm25_raw[i]),
                tfidf_score=float(tfidf_raw[i]),
            )
            for i in top_indices
        ]

    def search_multipart(
        self, query: str, top_k: int = 5, mode: str = "hybrid"
    ) -> list[RetrievedChunk]:
        """Search full query plus sub-clauses for two-part questions, deduplicating."""
        results = self.search(query, top_k=top_k, mode=mode)
        # Split on '?' or ' and ' when query looks multi-part
        parts = [
            p.strip()
            for p in re.split(r"\?+|\band\b", query, flags=re.IGNORECASE)
            if len(tokenize(p)) >= 2
        ]
        if len(parts) <= 1:
            return results

        seen: dict[str, RetrievedChunk] = {r.chunk.section_id: r for r in results}
        ordered = list(results)
        for part in parts:
            for item in self.search(part, top_k=2, mode=mode):
                if item.chunk.section_id not in seen:
                    seen[item.chunk.section_id] = item
                    ordered.append(item)
        return ordered[: max(top_k, 6)]
