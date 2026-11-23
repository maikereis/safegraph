from safegraph_qa.core.models import Question
from safegraph_qa.core.ports import QAPipeline
from safegraph_qa.pipelines import graph_rag, no_context, vector_rag
from safegraph_qa.pipelines.graph_rag import GraphRagPipeline
from safegraph_qa.pipelines.no_context import NoContextPipeline
from safegraph_qa.pipelines.vector_rag import VectorRagPipeline
from safegraph_qa.text_retrieval.corpus import Chunk

QUESTION = Question("How to install this WEG motor", id="Q1")


class StubRetriever:
    def __init__(self, hits):
        self.hits, self.calls = hits, []

    def retrieve(self, query, k=5):
        self.calls.append((query, k))
        return self.hits[:k]


def test_all_pipelines_satisfy_the_strategy_interface(chat_model, knowledge_base, text_index):
    for pipeline in (
        NoContextPipeline(chat_model),
        VectorRagPipeline(text_index, chat_model),
        GraphRagPipeline(knowledge_base, chat_model),
    ):
        assert isinstance(pipeline, QAPipeline)


def test_no_context_sends_bare_question(chat_model):
    result = NoContextPipeline(chat_model).answer(QUESTION)
    system, user = chat_model.calls[0]
    assert system.content == no_context.SYSTEM_PROMPT == "You are a technical assistant. Answer the user's question."
    assert user.content.startswith(QUESTION.text + "\n\n---\nQuestion (repeated): " + QUESTION.text)
    assert (result.pipeline, result.answer, result.evidence) == ("no-context", "fake answer", ())
    assert len(chat_model.calls) == 1  # no translation without retrieval; "fake answer" needs no rewrite
    assert result.metadata["model"] == "fake-model"


def test_vector_pipeline_passes_k_and_builds_evidence(chat_model):
    hits = [(Chunk("abb#0003", "abb", "abb text"), 0.9), (Chunk("nr10#0001", "nr10", "nr text"), 0.5)]
    retriever = StubRetriever(hits)
    result = VectorRagPipeline(retriever, chat_model, k=2).answer(QUESTION)

    assert retriever.calls == [(QUESTION.text + "\nfake answer", 2)]  # question plus the model's translation
    assert [e.citation for e in result.evidence] == ["abb#0003", "nr10#0001"]
    assert result.evidence[0].metadata == {"source_file": "abb", "manufacturer": "abb"}
    assert "manufacturer" not in result.evidence[1].metadata
    assert result.metadata == {"model": "fake-model", "knowledge_source": "corpus", "k": 2, "language": "en",
                               "extra_calls": ["translate"], "translation": "fake answer"}


def test_vector_prompt_reports_actual_k():
    hits = [(Chunk("weg#0001", "weg", "body"), 0.25)]
    _, user = vector_rag.build_messages("q", hits)
    assert "top-1 by semantic similarity" in user.content
    assert "[weg#0001] (similarity=0.250, source=weg)\nbody" in user.content


def test_graph_pipeline_tags_only_motor_specific_evidence(chat_model, knowledge_base):
    result = GraphRagPipeline(knowledge_base, chat_model).answer(QUESTION)
    by_citation = {e.citation: e for e in result.evidence}

    assert by_citation["WEG IOM Manual §6.9"].metadata["manufacturer"] == "weg"
    assert by_citation["WEG IOM Manual §8.2.1, Table 8.1"].metadata["tier"] == "context"
    assert "manufacturer" not in by_citation["NR-10 §10.6.5"].metadata
    assert result.metadata["manufacturer"] == "WEG S.A." and result.metadata["motor"] == "WEG W22 motor"


def test_graph_prompt_flags_assumption_facts(knowledge_base):
    _, user = graph_rag.build_messages(QUESTION.text, knowledge_base.retrieve(QUESTION.text))
    assumption_line = next(line for line in user.content.splitlines() if "NR-10 §10.13.1" in line)
    assert assumption_line.endswith(graph_rag.ASSUMPTION_FLAG)
    assert "EQUIPMENT: WEG W22 motor (manufacturer: WEG S.A.)" in user.content
    assert "MODEL: W22" in user.content


def test_graph_prompt_for_unresolved_question_forbids_guessing(knowledge_base):
    result = knowledge_base.retrieve("How do I install a Siemens motor")
    _, user = graph_rag.build_messages("How do I install a Siemens motor", result)
    assert "No equipment could be identified" in user.content
    assert "do not attempt to answer" in user.content


class ModelWithSettings:
    model_name = "m"
    generation_settings = {"temperature": 0.0, "seed": 1}

    def __init__(self):
        self.last_usage = None

    def complete(self, messages):
        self.last_usage = {"prompt_tokens": 10, "context_truncation_suspected": False}
        return "answer"


def test_pipelines_record_generation_settings_and_usage_of_the_call(knowledge_base):
    result = GraphRagPipeline(knowledge_base, ModelWithSettings()).answer(QUESTION)
    assert result.metadata["model"] == "m"
    assert result.metadata["generation"] == {"temperature": 0.0, "seed": 1}
    assert result.metadata["usage"]["prompt_tokens"] == 10
    assert "generation" not in NoContextPipeline(_FakeModel()).answer(QUESTION).metadata


class _FakeModel:
    model_name = "fake"

    def complete(self, messages):
        return "x"
