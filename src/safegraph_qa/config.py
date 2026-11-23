"""Application configuration: plain, immutable values with sensible defaults.

Built by the CLI from command-line flags. Nothing reads environment variables
or config files implicitly; add that here if it becomes necessary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from safegraph_qa.llm.ollama import (
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_OLLAMA_URL,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)
from safegraph_qa.text_retrieval.embeddings import DEFAULT_EMBED_MODEL, DEFAULT_EMBED_URL
from safegraph_qa.text_retrieval.hybrid import DEFAULT_RERANKER


@dataclass(frozen=True)
class OllamaConfig:
    """Settings for the Ollama chat adapter.

    Attributes:
        model: Ollama model tag shared by every pipeline (fair comparison).
        url: Chat endpoint URL.
        temperature: Sampling temperature (Qwen3's recommended 0.7 by default;
            greedy decoding can loop). Reproducibility comes from ``seed``.
        top_p: Nucleus-sampling threshold.
        top_k: Top-k sampling.
        think: Whether to enable the model's reasoning phase.
        seed: Sampling seed sent with every request.
        num_ctx: Context window in tokens, sent with every request so a long
            graph prompt is not silently truncated by Ollama's default.
        num_predict: Maximum answer tokens, so no call can run unbounded.
        timeout_seconds: HTTP timeout per request.
    """

    model: str = "qwen3:4b-instruct-2507-q4_K_M"
    url: str = DEFAULT_OLLAMA_URL
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float | None = DEFAULT_TOP_P
    top_k: int | None = DEFAULT_TOP_K
    think: bool = False
    seed: int | None = DEFAULT_SEED
    num_ctx: int | None = DEFAULT_NUM_CTX
    num_predict: int | None = DEFAULT_NUM_PREDICT
    timeout_seconds: float = 300.0


@dataclass(frozen=True)
class EmbeddingConfig:
    """Settings for the vector-rag retriever.

    Attributes:
        model: Ollama embedding model (``bge-m3`` is multilingual: the corpus mixes English and Portuguese).
        url: Embed endpoint URL.
        query_prefix: Text put before each query, for models that expect one (``nomic-embed-text``:
            ``"search_query: "``); empty for ``bge-m3``.
        document_prefix: Text put before each chunk (``nomic-embed-text``: ``"search_document: "``).
        cache_dir: Where chunk embeddings are kept between runs; ``None`` means ``<corpus_dir>/.embeddings``.
        on_gpu: Put the embedding model on the GPU; by default it runs on the CPU, leaving the GPU to the
            chat model.
    """

    model: str = DEFAULT_EMBED_MODEL
    url: str = DEFAULT_EMBED_URL
    query_prefix: str = ""
    document_prefix: str = ""
    cache_dir: Path | None = None
    on_gpu: bool = False


@dataclass(frozen=True)
class RerankConfig:
    """Settings for the hybrid-rag reranker.

    Attributes:
        model: Hugging Face cross-encoder id (multilingual ``BAAI/bge-reranker-v2-m3`` by default).
        device: ``"cpu"`` (default, leaves the GPU to the chat model) or e.g. ``"cuda"``.
        candidates: Fused BM25 + dense candidates the reranker scores.
    """

    model: str = DEFAULT_RERANKER
    device: str = "cpu"
    candidates: int = 30


@dataclass(frozen=True)
class AppConfig:
    """Top-level application settings.

    Attributes:
        corpus_dir: Directory of plain-text corpus files for vector RAG.
        graph_dir: Directory containing ``data/ontology/*.ttl`` for graph RAG.
        top_k: Number of chunks the vector-rag pipeline retrieves.
        dry_run: Skip LLM calls; run retrieval and prompt building only.
        ollama: LLM adapter settings.
        embedding: Embedding retriever settings.
        rerank: Hybrid-rag reranker settings.
    """

    corpus_dir: Path = Path("data/corpus")
    graph_dir: Path = Path(".")
    top_k: int = 5
    dry_run: bool = False
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
