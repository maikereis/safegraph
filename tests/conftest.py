"""Shared fixtures: on-disk sample data and test doubles."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from safegraph_qa.core.models import ChatMessage, Evidence, PipelineResult, Question
from safegraph_qa.graph_retrieval.retrieval import GraphKnowledgeBase
from safegraph_qa.text_retrieval.embeddings import HashingEmbedder, build_index

FIXTURES = Path(__file__).parent / "fixtures"


class FakeChatModel:
    """Records prompts and returns a canned answer."""

    def __init__(self, answer: str = "fake answer", model_name: str = "fake-model") -> None:
        self.answer = answer
        self._model_name = model_name
        self.calls: list[tuple[ChatMessage, ...]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        self.calls.append(tuple(messages))
        return self.answer


@pytest.fixture
def chat_model() -> FakeChatModel:
    return FakeChatModel()


@pytest.fixture(scope="session")
def graph_dir() -> Path:
    return FIXTURES / "graph"


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    return FIXTURES / "corpus"


@pytest.fixture(scope="session")
def knowledge_base(graph_dir: Path) -> GraphKnowledgeBase:
    return GraphKnowledgeBase.from_directory(graph_dir)


@pytest.fixture(scope="session")
def text_index(corpus_dir: Path):
    return build_index(corpus_dir, HashingEmbedder())


def make_result(
    answer: str = "",
    evidence: Sequence[Evidence] = (),
    pipeline: str = "p",
    question: Question | None = None,
    **kwargs,
) -> PipelineResult:
    """Builds a PipelineResult with sensible defaults for metric/aggregation tests."""
    return PipelineResult(
        pipeline=pipeline,
        question=question or Question("How to install this WEG motor", id="Q1", expected_manufacturer="WEG S.A."),
        answer=answer,
        evidence=tuple(evidence),
        **kwargs,
    )
