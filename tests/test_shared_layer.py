"""Shared layer applied identically to every pipeline, graph relevance ordering, status variant (real graph)."""

from pathlib import Path

import pytest

from safegraph_qa.core.models import ChatMessage, Question
from safegraph_qa.graph_retrieval.retrieval import GraphKnowledgeBase
from safegraph_qa.pipelines.graph_rag import GraphRagPipeline, rank_facts
from safegraph_qa.pipelines.no_context import NoContextPipeline
from safegraph_qa.pipelines.shared import CLOSING, bilingual_query, detect_language, with_closing
from safegraph_qa.pipelines.vector_rag import VectorRagPipeline


class ScriptedChatModel:
    """Returns the scripted answers in order (the last one repeats) and records every call."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.calls: list = []

    @property
    def model_name(self) -> str:
        return "scripted"

    def complete(self, messages):
        self.calls.append(tuple(messages))
        return self.answers[min(len(self.calls), len(self.answers)) - 1]


@pytest.fixture(scope="module")
def real_kb():
    return GraphKnowledgeBase.from_directory(Path(__file__).parents[1])


@pytest.mark.parametrize(("text", "lang"), [
    ("How do I install this WEG motor?", "en"),
    ("Como instalar este motor WEG?", "pt"),
    ("Posso abrir a caixa?", "pt"),
    ("É seguro abrir a caixa de ligação do motor ABB enquanto ele está energizado?", "pt"),
    ("Não. Nunca abra a caixa de ligação energizada [ABB manual §2 Safety considerations].", "pt"),
    ("No. Do not open the terminal box while it is energized [ABB manual §2 Safety considerations].", "en"),
])
def test_language_detection(text, lang):
    assert detect_language(text) == lang


def test_closing_repeats_the_question_in_the_last_user_message():
    messages = (ChatMessage("system", "s"), ChatMessage("user", "context"))
    out = with_closing(messages, "Posso abrir a caixa?")
    assert out[0] == messages[0] and out[1].content.startswith("context")
    assert "Question (repeated): Posso abrir a caixa?" in out[1].content and CLOSING["pt"] in out[1].content


def test_bilingual_query_keeps_only_the_first_line_and_tolerates_empty():
    calls: list[str] = []
    query, translation = bilingual_query(ScriptedChatModel("Como lubrificar?\nnote"), "How to grease?", calls)
    assert (query, translation, calls) == ("How to grease?\nComo lubrificar?", "Como lubrificar?", ["translate"])
    assert bilingual_query(ScriptedChatModel(""), "How to grease?", [])[0] == "How to grease?"


def test_relevance_ordering_puts_the_asked_fact_first(real_kb):
    q = "What is the regreasing interval for the WEG motor's bearing?"
    ranked = rank_facts(real_kb.retrieve(q).facts, q)
    assert "Table 8.1" in ranked[0][1].source and ranked[0][0] >= ranked[-1][0]


def test_graph_rag_adds_and_removes_no_facts(real_kb):
    q = "What is the regreasing interval for the WEG motor's bearing?"
    model = ScriptedChatModel("", "Every 25,000 h [WEG IOM Manual §8.2.1].")  # empty translation, then answer
    result = GraphRagPipeline(real_kb, model).answer(Question(q))
    assert sorted(e.text for e in result.evidence) == sorted(f.text for f in real_kb.retrieve(q).facts)


def _pipelines(real_kb, text_index, model):
    return [NoContextPipeline(model), VectorRagPipeline(text_index, model), GraphRagPipeline(real_kb, model)]


def test_every_pipeline_applies_the_same_closing_and_language_guard(real_kb, text_index):
    question = Question("Posso abrir a caixa de ligação do motor WEG energizado?")
    for index in range(3):
        # retrieval pipelines spend one call on the translation; the rest is identical for all three
        translation = ["Can I open the WEG terminal box while energized?"] if index else []
        model = ScriptedChatModel(*translation, "No, never open it energized.", "Não, nunca abra energizado.")
        result = _pipelines(real_kb, text_index, model)[index].answer(question)
        assert result.answer == "Não, nunca abra energizado."
        assert result.metadata["extra_calls"] == (["translate"] if index else []) + ["language"]
        assert result.prompt[-1].content.endswith(CLOSING["pt"])


def test_right_language_answer_is_not_rewritten(real_kb, text_index):
    for index in range(3):
        translation = ["How do I grease the bearing?"] if index else []
        model = ScriptedChatModel(*translation, "Lubrifique a cada 25.000 h.")
        result = _pipelines(real_kb, text_index, model)[index].answer(Question("Como lubrificar o rolamento?"))
        assert "language" not in result.metadata["extra_calls"]


def test_status_footer_states_unreviewed_merge_and_withheld_risk(real_kb):
    model = ScriptedChatModel("", "Both manuals warn of bearing and shaft damage [WEG IOM Manual §6.4.3 Pulley and "
                                  "Belt Coupling] [ABB manual §4.7 Radial forces and belt drives].")
    result = GraphRagPipeline(real_kb, model, status_footer=True).answer(
        Question("Do the WEG and ABB manuals describe the same failure mode for excessive belt tension?"))
    assert result.pipeline == "graph-rag-status"
    assert "not yet reviewed" in result.answer and "level of risk not assessed" in result.answer
    assert result.metadata["footer_items"] >= 2


def test_risk_level_questions_get_the_withheld_note_even_uncited(real_kb):
    model = ScriptedChatModel("", "The retrieved facts do not give a risk level [WEG IOM Manual §8.2.1].")
    result = GraphRagPipeline(real_kb, model, status_footer=True).answer(
        Question("What is the level of risk (criticality) of bearing overheating from over-greasing on the WEG motor?"))
    assert "level of risk not assessed" in result.answer


def test_compared_graph_rag_never_appends_a_footer(real_kb):
    model = ScriptedChatModel("", "Both manuals warn of bearing damage [ABB manual §4.7 Radial forces and belt "
                                  "drives].")
    result = GraphRagPipeline(real_kb, model).answer(
        Question("Do the WEG and ABB manuals describe the same failure mode for excessive belt tension?"))
    assert result.pipeline == "graph-rag" and "---" not in result.answer


def test_structured_and_status_are_separate_variants(real_kb):
    with pytest.raises(ValueError):
        GraphRagPipeline(real_kb, ScriptedChatModel(""), structured=True, status_footer=True)
