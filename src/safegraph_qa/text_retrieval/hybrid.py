"""Hybrid text retrieval: BM25 + dense embeddings, reciprocal-rank fusion, manufacturer filter, cross-encoder rerank.

The stronger text baseline the review asked for. Over the same 200-word chunks as vector-rag:

  1. Manufacturer filter: when the query names exactly one manufacturer (WEG or ABB), the other manufacturer's
     manual is dropped; regulations and standards are always kept. A question naming both, or neither, is not
     filtered. (The graph pipeline gets the same information by resolving the motor.)
  2. Two candidate lists over the remaining chunks: BM25 (lexical; exact terms such as clause numbers, frame
     sizes and units) and cosine similarity of ``bge-m3`` embeddings (semantic, multilingual).
  3. Reciprocal-rank fusion (RRF, k = 60) of the two lists; the best ``candidates`` chunks go on.
  4. A cross-encoder (default ``BAAI/bge-reranker-v2-m3``, multilingual) scores each (query, chunk) pair, and
     the top ``k`` by that score are returned.

BM25 is implemented here (no extra dependency). The cross-encoder needs the optional ``sentence-transformers``
package (``pip install "safegraph-qa[rerank]"``) and runs on the CPU by default, leaving the GPU to the chat
model. ``LexicalReranker`` is a stand-in for dry runs and tests; it must never be used for reported results.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from safegraph_qa.text_retrieval.corpus import MANUFACTURER_TAGS, Chunk
from safegraph_qa.text_retrieval.embeddings import EmbeddingIndex

DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"
RRF_K = 60
_MANUFACTURER_NAMES = {"weg": re.compile(r"\bWEG\b", re.IGNORECASE), "abb": re.compile(r"\bABB\b", re.IGNORECASE)}
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def fold(text: str) -> str:
    """Lower case without diacritics, so "manutenção" and "manutencao" are one term."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def bm25_tokens(text: str) -> list[str]:
    """Terms for BM25: folded words and numbers (``12.6.2`` and ``0,05`` stay whole)."""
    return _TOKEN.findall(fold(text))


class BM25:
    """Okapi BM25 over a fixed list of texts.

    Args:
        texts: The documents.
        k1: Term-frequency saturation.
        b: Length normalisation.
    """

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._docs = [Counter(bm25_tokens(t)) for t in texts]
        self._lengths = np.array([sum(d.values()) for d in self._docs], dtype=np.float64)
        self._avg = float(self._lengths.mean()) if len(self._docs) else 0.0
        frequency: Counter[str] = Counter()
        for doc in self._docs:
            frequency.update(doc.keys())
        n = len(self._docs)
        self._idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}
        self._k1, self._b = k1, b

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for ``query`` (repeated query terms count once)."""
        out = np.zeros(len(self._docs))
        norm = self._k1 * (1 - self._b + self._b * self._lengths / (self._avg or 1.0))
        for term in set(bm25_tokens(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([doc.get(term, 0) for doc in self._docs], dtype=np.float64)
            out += idf * tf * (self._k1 + 1) / (tf + norm)
        return out


class Reranker(Protocol):
    """Scores (query, passage) pairs; higher is more relevant."""

    @property
    def model_name(self) -> str:
        """Identifies the reranker (run metadata)."""
        ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage."""
        ...


class CrossEncoderReranker:
    """``Reranker`` backed by a ``sentence-transformers`` cross-encoder (loaded on first use).

    Args:
        model: Hugging Face model id.
        device: ``"cpu"`` (default, leaves the GPU to the chat model) or e.g. ``"cuda"``.
        max_length: Token limit per pair (a 200-word chunk plus a question fits in 512).
        batch_size: Pairs per forward pass.
    """

    def __init__(self, model: str = DEFAULT_RERANKER, device: str = "cpu", max_length: int = 512,
                 batch_size: int = 8) -> None:
        self._model_id, self._device, self._max_length, self._batch_size = model, device, max_length, batch_size
        self._model: Any = None

    @property
    def model_name(self) -> str:
        """The Hugging Face model id."""
        return self._model_id

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Cross-encoder relevance of each passage to ``query``."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - depends on the optional extra
                raise RuntimeError('hybrid-rag needs the reranker: pip install "safegraph-qa[rerank]" '
                                   "(sentence-transformers)") from exc
            self._model = CrossEncoder(self._model_id, device=self._device, max_length=self._max_length)
        if not passages:
            return []
        scores = self._model.predict([(query, p) for p in passages], batch_size=self._batch_size,
                                     show_progress_bar=False)
        return [float(s) for s in scores]


class LexicalReranker:
    """Stand-in reranker (BM25 over the candidates), for dry runs and tests only."""

    model_name = "lexical-stand-in"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """BM25 scores among the passages themselves."""
        return [float(s) for s in BM25(passages).scores(query)] if passages else []


def named_manufacturers(query: str) -> set[str]:
    """Corpus tags of the manufacturers the query names."""
    return {tag for tag, pattern in _MANUFACTURER_NAMES.items() if pattern.search(query)}


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal-rank fusion: ``sum(1 / (k + rank))`` over the lists an item appears in (rank from 1)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


class HybridIndex:
    """BM25 + dense candidates, RRF, manufacturer filter, cross-encoder rerank (satisfies ``ChunkRetriever``).

    Args:
        dense: The vector-rag embedding index (its chunks are the documents).
        reranker: Scores the fused candidates.
        candidates: Fused candidates passed to the reranker.
        per_list: Candidates taken from each of the BM25 and dense rankings before fusion.
    """

    def __init__(self, dense: EmbeddingIndex, reranker: Reranker, candidates: int = 30, per_list: int = 50) -> None:
        self.chunks: list[Chunk] = dense.chunks
        self._dense = dense
        self._bm25 = BM25([c.text for c in self.chunks])
        self._reranker = reranker
        self._candidates, self._per_list = candidates, per_list
        self.last_trace: dict[str, Any] = {}

    @property
    def model_name(self) -> str:
        """Embedding model plus reranker, for the run metadata."""
        return f"{self._dense.model_name}+bm25+{self._reranker.model_name}"

    def allowed(self, query: str) -> np.ndarray:
        """Mask of chunks kept by the manufacturer filter."""
        named = named_manufacturers(query)
        if len(named) != 1:
            return np.ones(len(self.chunks), dtype=bool)
        return np.array([c.source_file not in MANUFACTURER_TAGS or c.source_file in named for c in self.chunks])

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """The ``k`` best chunks for ``query`` with their reranker scores."""
        mask = self.allowed(query)
        keep = np.flatnonzero(mask)
        lexical = self._bm25.scores(query)[keep]
        dense = self._dense.scores(query)[keep]
        by_lexical = [int(keep[i]) for i in np.argsort(-lexical, kind="stable")[:self._per_list] if lexical[i] > 0]
        by_dense = [int(keep[i]) for i in np.argsort(-dense, kind="stable")[:self._per_list]]
        fused = rrf([by_lexical, by_dense])
        pool = sorted(fused, key=lambda i: (-fused[i], i))[:self._candidates]
        scores = self._reranker.score(query, [self.chunks[i].text for i in pool])
        ranked = sorted(zip(pool, scores, strict=True), key=lambda x: (-x[1], pool.index(x[0])))[:k]
        self.last_trace = {"filtered_to": sorted(named_manufacturers(query)) if len(named_manufacturers(query)) == 1
                           else None, "pool": len(pool)}
        return [(self.chunks[i], float(s)) for i, s in ranked]
