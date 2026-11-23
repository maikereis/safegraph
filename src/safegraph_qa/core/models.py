"""Domain models shared by every pipeline, the runner, and the evaluators.

These types are deliberately plain dataclasses with no dependency on any
retrieval library, LLM provider, or file format. Each bounded context
(text retrieval, graph retrieval, LLM access) keeps its own internal types
and translates them into these at its boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


def manufacturer_key(label: str) -> str:
    """Normalizes a manufacturer label to a short key, e.g. ``"WEG S.A." -> "weg"``.

    Retrievers tag evidence with this key and evaluators compare against it,
    so both sides must use the same normalization.
    """
    return label.split()[0].lower()


@dataclass(frozen=True)
class Question:
    """A question to put to one or more pipelines.

    Attributes:
        text: The natural-language question.
        id: Stable identifier used to line answers up across pipelines and
            repeats (e.g. ``"Q1"``). Defaults to the question text.
        expected_manufacturer: Manufacturer label the question is about, as it
            appears in the knowledge graph (e.g. ``"WEG S.A."``), or ``None``
            when the question names none. Used only by evaluators.
        note: Free-text annotation for humans; never scored.
        category: Question type, e.g. ``"numeric_lookup"``, ``"unsafe_request"``.
        expect: Machine-checkable expectations, keyed by knowledge source
            (``"default"``, ``"graph"``, ``"corpus"``, ``"none"``). Each value
            may hold ``behavior`` (``"answer"``, ``"abstain"``, ``"refuse"``
            or ``"correct_premise"``), ``must_include`` and
            ``must_not_include`` (lists of case-insensitive regular
            expressions). A source-specific entry overrides the keys it sets
            in ``"default"`` (``must_not_include`` is always inherited;
            ``must_include`` is not when the entry changes the behavior),
            because the right behavior can depend on what a
            pipeline can see: a fact present in the manual but not in the
            pilot graph should be answered by text RAG and abstained on by
            graph RAG.
        sources: Where the reference answer lives (e.g. ``"NR-06 §6.5.1(c)"``),
            for human verification.
        verified: How and when the expectations were checked against the
            source documents.
        tags: Free labels used to define reporting subsets, e.g.
            ``"safety_critical"``; every tag becomes a subset in the exported
            tables.
        compares_manufacturers: The question deliberately concerns several
            manufacturers (a comparison or a cross-manufacturer trap), so
            evidence or citations from more than one are expected, not a
            targeting error.
        split: ``"validation"`` or ``"test"``, or ``None`` for an unsplit
            question set. Validation questions are for choices made before the
            reported run (a threshold, a prompt change); reported numbers come
            from the test split. Reported as a subset like a tag.
    """

    text: str
    id: str = ""
    expected_manufacturer: str | None = None
    note: str | None = None
    category: str | None = None
    expect: Mapping[str, Any] = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    verified: str | None = None
    compares_manufacturers: bool = False
    tags: tuple[str, ...] = ()
    split: str | None = None

    def __post_init__(self) -> None:
        if not self.id:
            object.__setattr__(self, "id", self.text)
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "tags", tuple(self.tags))

    def __hash__(self) -> int:
        return hash((self.id, self.text))


@dataclass(frozen=True)
class ChatMessage:
    """One message in a chat-style LLM prompt.

    Attributes:
        role: ``"system"``, ``"user"`` or ``"assistant"``.
        content: The message text.
    """

    role: str
    content: str


@dataclass(frozen=True)
class Evidence:
    """One piece of retrieved context that a pipeline showed to the model.

    Attributes:
        citation: The exact identifier the model was told to cite for this
            evidence (a chunk ID such as ``"weg#0084"`` or a clause such as
            ``"NR-10 §10.13.1"``).
        text: The evidence content shown to the model.
        score: Retrieval score, when the retriever produces one.
        metadata: Retriever-specific details (section, source file, why the
            item was included, manufacturer key, ...).
    """

    citation: str
    text: str
    score: float | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineResult:
    """The standardized output of one pipeline run on one question.

    Attributes:
        pipeline: Name of the pipeline that produced the result.
        question: The question that was asked.
        answer: The generated answer text (empty when the run failed).
        evidence: Everything the pipeline put in front of the model.
        prompt: The exact messages sent to the model.
        metadata: Pipeline-specific execution details (model name, resolved
            motor, coverage gaps, ``k``, ...).
        run_index: Repeat number when a question is asked several times.
        latency_seconds: Wall-clock duration, filled in by the runner.
        error: Error description when the run failed, otherwise ``None``.
    """

    pipeline: str
    question: Question
    answer: str
    evidence: tuple[Evidence, ...] = ()
    prompt: tuple[ChatMessage, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    run_index: int = 0
    latency_seconds: float | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        """Whether the pipeline produced an answer without raising."""
        return self.error is None

    @classmethod
    def failure(cls, pipeline: str, question: Question, error: str, run_index: int = 0) -> PipelineResult:
        """Builds the result recorded when a pipeline raised an exception.

        Args:
            pipeline: Name of the failing pipeline.
            question: The question being answered.
            error: Human-readable error description.
            run_index: Repeat number of the failed run.

        Returns:
            A result with an empty answer and ``error`` set.
        """
        return cls(pipeline=pipeline, question=question, answer="", run_index=run_index, error=error)
