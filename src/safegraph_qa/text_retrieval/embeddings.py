"""Dense retrieval over corpus chunks: embeddings from a local Ollama server, cosine search.

The text baseline is a standard embedding RAG: the same 200-word chunks as before, each embedded once, and
the top-k chunks by cosine similarity to the query embedding. The default model, ``bge-m3``, is multilingual,
so English questions can reach the Portuguese regulations by meaning (the pipelines also add a translation of
the question to the query, as they do for graph retrieval).

The embedding model runs on the CPU by default (Ollama option ``num_gpu: 0``), so it takes no GPU memory from
the chat model: on an 8 GB card the two together can overcommit the GPU during a long run. Embedding one short
query on the CPU takes milliseconds; the corpus is embedded once and cached.

Chunk embeddings are cached on disk, keyed by the model, the prefixes and the exact chunk texts, so the corpus
is embedded once per model and any change to the corpus or the model is a cache miss, never a stale hit.

``HashingEmbedder`` is a lexical stand-in for dry runs and tests (no Ollama needed). It is not a semantic
embedding and must never be used for reported results.
"""

from __future__ import annotations

import hashlib
import logging
import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import requests

from safegraph_qa.core.ports import ChatModelUnavailableError
from safegraph_qa.text_retrieval.corpus import Chunk, load_corpus

logger = logging.getLogger(__name__)

DEFAULT_EMBED_URL = "http://localhost:11434/api/embed"
DEFAULT_EMBED_MODEL = "bge-m3"


class Embedder(Protocol):
    """Turns texts into vectors."""

    @property
    def model_name(self) -> str:
        """Identifies the embedding model (part of the cache key and of the run metadata)."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order."""
        ...


class OllamaEmbedder:
    """``Embedder`` backed by Ollama's ``/api/embed`` endpoint.

    Args:
        model: Ollama embedding model tag, e.g. ``"bge-m3"``, ``"nomic-embed-text"``.
        url: Full URL of the embed endpoint.
        batch_size: Texts per request.
        timeout_seconds: HTTP timeout per request.
        on_gpu: Let Ollama put the embedding model on the GPU (default: CPU only, leaving the GPU to the chat
            model).
        session: Optional ``requests``-compatible object exposing ``post``; injectable for tests.
    """

    def __init__(self, model: str = DEFAULT_EMBED_MODEL, url: str = DEFAULT_EMBED_URL, batch_size: int = 32,
                 timeout_seconds: float = 300.0, on_gpu: bool = False, session: Any = None) -> None:
        self._on_gpu = on_gpu
        self._model = model
        self._url = url
        self._batch_size = batch_size
        self._timeout = timeout_seconds
        self._session = session or requests

    @property
    def model_name(self) -> str:
        """The Ollama model tag."""
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeds ``texts`` in batches; long texts are truncated by Ollama to the model's context."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start:start + self._batch_size])
            try:
                payload: dict[str, Any] = {"model": self._model, "input": batch, "truncate": True}
                if not self._on_gpu:
                    payload["options"] = {"num_gpu": 0}  # CPU only: no GPU memory taken from the chat model
                response = self._session.post(self._url, json=payload, timeout=self._timeout)
                response.raise_for_status()
            except requests.RequestException as exc:
                raise ChatModelUnavailableError(
                    f"Ollama embeddings failed at {self._url} for model {self._model!r} ({exc}). "
                    f"Is Ollama running, and was the model pulled (`ollama pull {self._model}`)?") from exc
            embeddings = response.json().get("embeddings") or []
            if len(embeddings) != len(batch):
                raise ChatModelUnavailableError(
                    f"Ollama returned {len(embeddings)} embeddings for {len(batch)} texts (model {self._model!r})")
            vectors.extend(embeddings)
        return vectors


class HashingEmbedder:
    """Lexical stand-in (hashed bag of words), for dry runs and tests only. Not a semantic embedding."""

    def __init__(self, dimensions: int = 512) -> None:
        self._dimensions = dimensions

    @property
    def model_name(self) -> str:
        """Marks results produced with the stand-in."""
        return f"hashing-stand-in-{self._dimensions}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Counts each lower-cased word of 3+ letters into a hashed bucket."""
        vectors = []
        for text in texts:
            vector = [0.0] * self._dimensions
            for word in re.findall(r"\w{3,}", text.lower()):
                vector[zlib.crc32(word.encode()) % self._dimensions] += 1.0
            vectors.append(vector)
        return vectors


def _normalized(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


class EmbeddingIndex:
    """Cosine-similarity search over chunk embeddings.

    Args:
        chunks: Chunks to index.
        embedder: Produces the vectors.
        cache_dir: Where to keep chunk embeddings between runs (``None``: no cache).
        query_prefix: Text put before every query (some models expect e.g. ``"search_query: "``).
        document_prefix: Text put before every chunk (e.g. ``"search_document: "``).

    Raises:
        ValueError: If ``chunks`` is empty.
    """

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, cache_dir: Path | None = None,
                 query_prefix: str = "", document_prefix: str = "") -> None:
        if not chunks:
            raise ValueError(
                "No chunks to index -- the corpus loader found zero recognized files. "
                "See the error logged above for what it found."
            )
        self.chunks = list(chunks)
        self._embedder = embedder
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._matrix = self._load_or_embed(cache_dir)

    @property
    def model_name(self) -> str:
        """The embedding model behind the index."""
        return self._embedder.model_name

    def _cache_key(self) -> str:
        digest = hashlib.sha256()
        for part in (self._embedder.model_name, self._document_prefix, *(c.chunk_id + "\0" + c.text
                                                                        for c in self.chunks)):
            digest.update(part.encode("utf-8") + b"\x1e")
        return digest.hexdigest()[:20]

    def _load_or_embed(self, cache_dir: Path | None) -> np.ndarray:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", self._embedder.model_name)
        path = cache_dir / f"{slug}-{self._cache_key()}.npy" if cache_dir else None
        if path is not None and path.exists():
            matrix = np.load(path)
            if matrix.shape[0] == len(self.chunks):
                return matrix
        logger.info("Embedding %d chunks with %s ...", len(self.chunks), self._embedder.model_name)
        matrix = _normalized(self._embedder.embed([self._document_prefix + c.text for c in self.chunks]))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, matrix)
        return matrix

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of every chunk to ``query``, in chunk order."""
        query_vector = _normalized(self._embedder.embed([self._query_prefix + query]))[0]
        similarities: np.ndarray = self._matrix @ query_vector
        return similarities

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Returns the ``k`` chunks most similar to ``query`` with their cosine scores."""
        similarities = self.scores(query)
        top = np.argsort(-similarities, kind="stable")[:k]
        return [(self.chunks[i], float(similarities[i])) for i in top]


def build_index(corpus_dir: Path, embedder: Embedder, cache_dir: Path | None = None, query_prefix: str = "",
                document_prefix: str = "") -> EmbeddingIndex:
    """Loads, chunks and embeds the corpus in ``corpus_dir``."""
    return EmbeddingIndex(load_corpus(corpus_dir), embedder, cache_dir, query_prefix, document_prefix)
