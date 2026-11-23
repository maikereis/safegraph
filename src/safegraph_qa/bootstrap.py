"""Composition root: the one place that wires configuration to infrastructure.

To add a pipeline, implement ``QAPipeline`` in ``safegraph_qa.pipelines`` and
add one ``PipelineSpec`` to ``build_registry``. The runner, evaluators and
report code need no changes.
"""

from __future__ import annotations

from functools import cached_property

from safegraph_qa.config import AppConfig
from safegraph_qa.core.ports import ChatModel
from safegraph_qa.evaluation.metrics import (
    ContextTruncationMetric,
    FaithfulnessMetric,
    ManufacturerTargetingMetric,
    Metric,
    ReferenceAnswerMetric,
    StructuredAnswerMetric,
)
from safegraph_qa.graph_retrieval.retrieval import GRAPH_FILES, GraphKnowledgeBase
from safegraph_qa.llm.dry_run import DryRunChatModel
from safegraph_qa.llm.ollama import OllamaChatModel
from safegraph_qa.pipelines.graph_rag import RENDERING_SUFFIX, GraphRagPipeline
from safegraph_qa.pipelines.no_context import NoContextPipeline
from safegraph_qa.pipelines.registry import PipelineRegistry, PipelineSpec
from safegraph_qa.pipelines.status_footer import STATUS_SUFFIX
from safegraph_qa.pipelines.structured import STRUCTURED_SUFFIX
from safegraph_qa.pipelines.vector_rag import VectorRagPipeline
from safegraph_qa.text_retrieval.embeddings import (
    Embedder,
    EmbeddingIndex,
    HashingEmbedder,
    OllamaEmbedder,
    build_index,
)
from safegraph_qa.text_retrieval.hybrid import CrossEncoderReranker, HybridIndex, LexicalReranker, Reranker


class AppContext:
    """Lazily built, shared infrastructure for one CLI invocation.

    Expensive resources (embedding index, parsed graph) are built at most once,
    and only if a selected pipeline or metric needs them.

    Args:
        config: Application settings.
        chat_model: Optional override, e.g. a fake in tests.
    """

    def __init__(self, config: AppConfig, chat_model: ChatModel | None = None,
                 embedder: Embedder | None = None) -> None:
        self.config = config
        self._chat_model_override = chat_model
        self._embedder_override = embedder

    @cached_property
    def chat_model(self) -> ChatModel:
        """The single model shared by every pipeline."""
        if self._chat_model_override is not None:
            return self._chat_model_override
        if self.config.dry_run:
            return DryRunChatModel()
        ollama = self.config.ollama
        return OllamaChatModel(
            model=ollama.model,
            url=ollama.url,
            temperature=ollama.temperature,
            think=ollama.think,
            seed=ollama.seed,
            num_ctx=ollama.num_ctx,
            num_predict=ollama.num_predict,
            top_p=ollama.top_p,
            top_k=ollama.top_k,
            timeout_seconds=ollama.timeout_seconds,
        )

    @cached_property
    def embedder(self) -> Embedder:
        """The embedding model for vector-rag (a lexical stand-in in dry runs, which must not be reported)."""
        if self._embedder_override is not None:
            return self._embedder_override
        if self.config.dry_run:
            return HashingEmbedder()
        embedding = self.config.embedding
        return OllamaEmbedder(embedding.model, embedding.url, timeout_seconds=self.config.ollama.timeout_seconds,
                              on_gpu=embedding.on_gpu)

    @cached_property
    def text_index(self) -> EmbeddingIndex:
        """Embedding index over ``config.corpus_dir`` (chunk embeddings cached on disk)."""
        embedding = self.config.embedding
        cache_dir = None if isinstance(self.embedder, HashingEmbedder) else (
            embedding.cache_dir or self.config.corpus_dir / ".embeddings")
        return build_index(self.config.corpus_dir, self.embedder, cache_dir, embedding.query_prefix,
                           embedding.document_prefix)

    @cached_property
    def hybrid_index(self) -> HybridIndex:
        """BM25 + dense + RRF + manufacturer filter + cross-encoder over the vector-rag chunks (hybrid-rag)."""
        rerank = self.config.rerank
        reranker: Reranker = (LexicalReranker() if self.config.dry_run or isinstance(self.embedder, HashingEmbedder)
                              else CrossEncoderReranker(rerank.model, rerank.device))
        return HybridIndex(self.text_index, reranker, candidates=rerank.candidates)

    @cached_property
    def knowledge_base(self) -> GraphKnowledgeBase:
        """SafeGraph graph loaded from ``config.graph_dir``."""
        return GraphKnowledgeBase.from_directory(self.config.graph_dir)

    def has_graph(self) -> bool:
        """Whether any SafeGraph ``.ttl`` file exists under ``config.graph_dir``."""
        return any((self.config.graph_dir / path).exists() for path in GRAPH_FILES)

    def reference_corpus_text(self) -> str | None:
        """Text defining "part of the project's sources" for authority checks.

        Returns:
            The whole graph's citable text, or ``None`` when no graph is
            available (the fabricated-authority score is then skipped).
        """
        return self.knowledge_base.corpus_text() if self.has_graph() else None


def build_registry(context: AppContext) -> PipelineRegistry:
    """Registers every available pipeline strategy."""
    return PipelineRegistry([
        PipelineSpec(
            NoContextPipeline.name,
            "Baseline: the bare question, no retrieval (model's parametric knowledge only)",
            lambda: NoContextPipeline(context.chat_model),
        ),
        PipelineSpec(
            VectorRagPipeline.name,
            "RAG: top-k chunks by embedding similarity to the question plus its translation, chunk-ID citations",
            lambda: VectorRagPipeline(context.text_index, context.chat_model, k=context.config.top_k),
        ),
        PipelineSpec(
            GraphRagPipeline.name,
            "Graph RAG: SafeGraph traversal for the question plus its translation, facts in relevance order, "
            "exact clause/section citations",
            lambda: GraphRagPipeline(context.knowledge_base, context.chat_model),
        ),
        PipelineSpec(
            VectorRagPipeline.name + STRUCTURED_SUFFIX,
            "Ablation: vector-rag citing excerpts by ID through JSON-schema-constrained output",
            lambda: VectorRagPipeline(context.text_index, context.chat_model, k=context.config.top_k,
                                      structured=True),
        ),
        PipelineSpec(
            "graph-rag" + STRUCTURED_SUFFIX,
            "Ablation: graph-rag citing facts by ID through JSON-schema-constrained output",
            lambda: GraphRagPipeline(context.knowledge_base, context.chat_model, structured=True),
        ),
        PipelineSpec(
            "hybrid-rag",
            "Stronger text baseline: BM25 + embeddings, reciprocal-rank fusion, manufacturer filter, cross-encoder "
            "rerank (needs the [rerank] extra)",
            lambda: VectorRagPipeline(context.hybrid_index, context.chat_model, k=context.config.top_k, hybrid=True),
        ),
        PipelineSpec(
            GraphRagPipeline.name + RENDERING_SUFFIX["facts"],
            "Ablation: graph-rag's facts as a flat cited list (no relations, statuses or coverage gaps)",
            lambda: GraphRagPipeline(context.knowledge_base, context.chat_model, rendering="facts"),
        ),
        PipelineSpec(
            GraphRagPipeline.name + RENDERING_SUFFIX["structure"],
            "Ablation: graph-rag's facts with the graph's relations, without statuses or coverage gaps",
            lambda: GraphRagPipeline(context.knowledge_base, context.chat_model, rendering="structure"),
        ),
        PipelineSpec(
            GraphRagPipeline.name + STATUS_SUFFIX,
            "Not compared: graph-rag plus a deterministic footer of the cited facts' epistemic qualifications",
            lambda: GraphRagPipeline(context.knowledge_base, context.chat_model, status_footer=True),
            default=False,
        ),
    ])


def build_metrics(context: AppContext) -> list[Metric]:
    """The default evaluators applied to every pipeline's results."""
    return [
        FaithfulnessMetric(context.reference_corpus_text()),
        ManufacturerTargetingMetric(),
        ContextTruncationMetric(),
        StructuredAnswerMetric(),
        ReferenceAnswerMetric(),
    ]
