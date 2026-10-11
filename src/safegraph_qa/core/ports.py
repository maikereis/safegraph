"""Interfaces (ports) the rest of the application depends on.

``QAPipeline`` is the Strategy interface: the runner and the evaluators only
ever see this contract, never a concrete pipeline. ``ChatModel`` is the port
that LLM adapters (e.g. ``safegraph_qa.llm.ollama.OllamaChatModel``) implement,
so no pipeline depends on a specific provider or HTTP client.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from safegraph_qa.core.models import ChatMessage, PipelineResult, Question


class ChatModelUnavailableError(RuntimeError):
    """Raised by a ChatModel adapter when its backend cannot be reached at all.

    Distinct from an ordinary per-request failure: the runner stops scheduling
    further runs when it sees this, because every remaining LLM call would fail
    the same way.
    """


@runtime_checkable
class ChatModel(Protocol):
    """A chat-completion model."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying model, recorded in result metadata."""
        ...

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        """Returns the model's final answer text for the given messages.

        Raises:
            ChatModelUnavailableError: If the backend cannot be reached.
        """
        ...


@runtime_checkable
class StructuredChatModel(ChatModel, Protocol):
    """A chat model that can be constrained to output JSON matching a schema."""

    def complete_json(self, messages: Sequence[ChatMessage], schema: Mapping[str, Any]) -> str:
        """Returns the model's answer as JSON text constrained by ``schema``.

        Raises:
            ChatModelUnavailableError: If the backend cannot be reached.
        """
        ...


@runtime_checkable
class QAPipeline(Protocol):
    """A question-answering strategy (retrieval + prompting + generation)."""

    @property
    def name(self) -> str:
        """Unique, stable pipeline identifier (e.g. ``"graph-rag"``)."""
        ...

    def answer(self, question: Question) -> PipelineResult:
        """Answers one question.

        Implementations fill in ``answer``, ``evidence``, ``prompt`` and
        ``metadata``; timing, repeat numbering and error capture are the
        runner's job.
        """
        ...
