"""No-context baseline: the model answers from parametric knowledge alone.

Ported from the former ``eval.py``'s ``build_baseline_messages``. It answers
"does retrieval help at all?" and shows, for example, whether the model
invents plausible NR clause numbers or lubrication intervals it cannot know.
It gets the same closing instructions and language guard as every pipeline
(``pipelines.shared``).
"""

from __future__ import annotations

from safegraph_qa.core.models import ChatMessage, PipelineResult, Question
from safegraph_qa.core.ports import ChatModel
from safegraph_qa.pipelines._metadata import model_metadata
from safegraph_qa.pipelines.shared import complete_with_language_guard, shared_metadata, with_closing

SYSTEM_PROMPT = "You are a technical assistant. Answer the user's question."


def build_messages(query: str) -> tuple[ChatMessage, ...]:
    """Builds the minimal, retrieval-free prompt."""
    return (ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", query))


class NoContextPipeline:
    """Strategy that sends the bare question to the model.

    Args:
        chat_model: The model to query.
    """

    name = "no-context"

    def __init__(self, chat_model: ChatModel) -> None:
        self._chat_model = chat_model

    def answer(self, question: Question) -> PipelineResult:
        """Answers the question without any retrieved context."""
        calls: list[str] = []
        messages = with_closing(build_messages(question.text), question.text)
        answer = complete_with_language_guard(self._chat_model, messages, question.text, calls)
        return PipelineResult(
            pipeline=self.name,
            question=question,
            answer=answer,
            prompt=messages,
            metadata={**model_metadata(self._chat_model), "knowledge_source": "none",
                      **shared_metadata(question.text, calls)},
        )
