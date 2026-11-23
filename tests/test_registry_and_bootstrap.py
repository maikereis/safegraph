import pytest

from safegraph_qa.bootstrap import AppContext, build_metrics, build_registry
from safegraph_qa.config import AppConfig, EmbeddingConfig
from safegraph_qa.core.models import PipelineResult, Question
from safegraph_qa.llm.dry_run import DryRunChatModel
from safegraph_qa.llm.ollama import OllamaChatModel
from safegraph_qa.pipelines.registry import PipelineRegistry, PipelineSpec, UnknownPipelineError
from safegraph_qa.text_retrieval.embeddings import HashingEmbedder, OllamaEmbedder


class CustomPipeline:
    name = "custom"

    def answer(self, question):
        return PipelineResult(pipeline=self.name, question=question, answer="ok")


def test_registry_builds_lazily_and_by_name():
    built = []

    def factory():
        built.append(1)
        return CustomPipeline()

    registry = PipelineRegistry([PipelineSpec("custom", "d", factory)])
    assert registry.names == ["custom"] and built == []
    assert registry.create("custom").answer(Question("q")).answer == "ok"
    with pytest.raises(UnknownPipelineError, match="available: custom"):
        registry.create("nope")


def test_registry_rejects_duplicates():
    spec = PipelineSpec("x", "d", CustomPipeline)
    with pytest.raises(ValueError):
        PipelineRegistry([spec, spec])


def test_default_registry_names_match_and_status_variant_is_not_compared(corpus_dir, graph_dir, chat_model,
                                                                          tmp_path):
    context = AppContext(AppConfig(corpus_dir=corpus_dir, graph_dir=graph_dir, embedding=EmbeddingConfig(
        cache_dir=tmp_path)), chat_model=chat_model, embedder=HashingEmbedder())
    registry = build_registry(context)
    assert registry.names == ["no-context", "vector-rag", "graph-rag", "vector-rag-structured", "graph-rag-structured",
                              "hybrid-rag", "graph-rag-facts", "graph-rag-structure", "graph-rag-status"]
    assert registry.default_names == registry.names[:-1]
    for name in registry.names:
        assert registry.create(name).name == name


def test_context_picks_chat_model_from_config():
    assert isinstance(AppContext(AppConfig(dry_run=True)).chat_model, DryRunChatModel)
    assert isinstance(AppContext(AppConfig()).chat_model, OllamaChatModel)


def test_context_uses_ollama_embeddings_except_in_dry_runs():
    assert isinstance(AppContext(AppConfig(dry_run=True)).embedder, HashingEmbedder)
    embedder = AppContext(AppConfig(embedding=EmbeddingConfig(model="nomic-embed-text"))).embedder
    assert isinstance(embedder, OllamaEmbedder) and embedder.model_name == "nomic-embed-text"


def test_reference_text_only_when_graph_present(tmp_path, graph_dir):
    assert AppContext(AppConfig(graph_dir=tmp_path)).reference_corpus_text() is None
    assert "NR-10" in AppContext(AppConfig(graph_dir=graph_dir)).reference_corpus_text()
    assert len(build_metrics(AppContext(AppConfig(graph_dir=graph_dir)))) == 5
