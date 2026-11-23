"""Citation by fact ID with JSON-schema-constrained output, and the scorer fixes it relies on."""

import json

import pytest

from safegraph_qa.core.models import Evidence, Question
from safegraph_qa.core.ports import StructuredChatModel
from safegraph_qa.evaluation.answer_analysis import check_citations, fabricated_authorities, unfounded_numbers
from safegraph_qa.evaluation.metrics import FaithfulnessMetric, StructuredAnswerMetric
from safegraph_qa.llm.dry_run import DryRunChatModel
from safegraph_qa.orchestration.runner import PipelineRunner
from safegraph_qa.pipelines.graph_rag import GraphRagPipeline
from safegraph_qa.pipelines.structured import answer_schema, parse_answer, render_answer
from safegraph_qa.pipelines.vector_rag import VectorRagPipeline
from safegraph_qa.text_retrieval.corpus import Chunk
from tests.conftest import FakeChatModel, make_result

WEG = Question("How to install this WEG motor", id="Q1", expected_manufacturer="WEG S.A.")


class FakeStructuredModel(FakeChatModel):
    """Returns canned JSON for complete_json and records the schema it was given."""

    def __init__(self, payload):
        super().__init__()
        self.payload, self.schemas = payload, []

    def complete_json(self, messages, schema):
        self.calls.append(tuple(messages))
        self.schemas.append(schema)
        return self.payload if isinstance(self.payload, str) else json.dumps(self.payload)


def _payload(*claims, gaps=()):
    return {"claims": [{"section": s, "fact_ids": ids, "text": t} for s, ids, t in claims], "coverage_gaps": list(gaps)}


# --- schema, parsing, rendering -------------------------------------------------------------

def test_schema_restricts_fact_ids_and_asks_for_sources_before_text():
    claim = answer_schema(["F1", "F2"])["properties"]["claims"]["items"]["properties"]
    assert claim["fact_ids"]["items"]["enum"] == ["F1", "F2"]
    assert list(claim) == ["section", "fact_ids", "text"]


def test_parse_answer_validates_shape_ids_and_sections():
    ok = parse_answer(json.dumps(_payload(("weird", ["F1", "F9"], "x"))), ["F1", "F2"])
    assert ok.valid and ok.claims[0].section == "other" and ok.claims[0].fact_ids == ("F1",)
    assert ok.invalid_fact_ids == ("F9",)
    assert not parse_answer("{not json", ["F1"]).valid
    assert parse_answer('{"answer": "x"}', ["F1"]).error == "missing 'claims' array"


def test_render_puts_each_exact_citation_in_its_own_brackets_and_gaps_without():
    parsed = parse_answer(json.dumps(_payload(
        ("procedure_step", ["F2"], "Level the motor."),
        ("safety_warning", ["F1", "F2", "F1"], "Disconnect power."),
        gaps=["No torque values."],
    )), ["F1", "F2"])
    text = render_answer(parsed, {"F1": "WEG IOM Manual §3", "F2": "WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT"})
    assert text.index("Critical safety") < text.index("Step-by-step")  # fixed section order
    assert "Disconnect power. [WEG IOM Manual §3] [WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT]" in text
    assert "- No torque values." in text and "[No torque" not in text


# --- pipelines ------------------------------------------------------------------------------

def test_graph_structured_pipeline_labels_facts_and_renders_exact_citations(knowledge_base):
    model = FakeStructuredModel(_payload(("safety_warning", ["F2"], "Disconnect the motor first.")))
    result = GraphRagPipeline(knowledge_base, model, structured=True).answer(WEG)
    assert result.pipeline == "graph-rag-structured"
    assert "[F1] " in result.prompt[1].content and "OUTPUT FORMAT" in result.prompt[0].content
    labeled = {e.metadata["fact_id"]: e.citation for e in result.evidence}
    assert model.schemas[0]["properties"]["claims"]["items"]["properties"]["fact_ids"]["items"]["enum"] == list(labeled)
    assert f"Disconnect the motor first. [{labeled['F2']}]" in result.answer
    assert result.metadata["structured"]["valid"] is True
    faith = FaithfulnessMetric("WEG NR-10").evaluate(result)
    assert faith["citation_faithfulness_pct"].value == 100.0


def test_unresolved_question_falls_back_to_plain_completion(knowledge_base):
    model = FakeStructuredModel(_payload())
    result = GraphRagPipeline(knowledge_base, model, structured=True).answer(Question("Install a Siemens motor"))
    assert model.schemas == [] and result.answer == "fake answer" and "structured" not in result.metadata


def test_model_without_structured_output_fails_the_run_cleanly(knowledge_base):
    assert not isinstance(FakeChatModel(), StructuredChatModel)
    result = PipelineRunner().run_one(GraphRagPipeline(knowledge_base, FakeChatModel(), structured=True), WEG)
    assert not result.succeeded and "does not support structured" in result.error


def test_dry_run_produces_no_answer_and_no_structured_metadata(knowledge_base):
    result = GraphRagPipeline(knowledge_base, DryRunChatModel(), structured=True).answer(WEG)
    assert result.answer == "" and "structured" not in result.metadata
    assert result.evidence[0].metadata["fact_id"] == "F1"


class StubRetriever:
    def retrieve(self, query, k=5):
        return [(Chunk("weg#0001", "weg", "Align to 0.05 mm."), 0.9), (Chunk("abb#0002", "abb", "Lock out."), 0.5)][:k]


def test_vector_structured_pipeline_cites_chunks_by_label():
    model = FakeStructuredModel(_payload(("procedure_step", ["F1"], "Align to 0.05 mm.")))
    result = VectorRagPipeline(StubRetriever(), model, structured=True).answer(WEG)
    assert result.pipeline == "vector-rag-structured"
    assert "[F1] weg#0001" in result.prompt[1].content
    assert "Align to 0.05 mm. [weg#0001]" in result.answer


# --- claim-level metric ---------------------------------------------------------------------

def _structured_result(claims, valid=True):
    evidence = [Evidence("S1", "Interval 25,000 hours.", metadata={"fact_id": "F1"}),
                Evidence("S2", "Clearance 0.05 mm.", metadata={"fact_id": "F2"})]
    details = {"valid": valid, "error": None if valid else "bad", "claims": claims, "invalid_fact_ids": []}
    return make_result(answer="rendered", evidence=evidence, metadata={"structured": details})


def test_structured_metric_checks_numbers_against_each_claims_own_facts():
    result = _structured_result([
        {"section": "procedure_step", "text": "Regrease every 25000 h.", "fact_ids": ["F1"]},
        {"section": "procedure_step", "text": "Clearance below 0.05 mm.", "fact_ids": ["F1"]},  # number is in F2
        {"section": "other", "text": "Use a torque of 40 Nm.", "fact_ids": []},
    ])
    scores = StructuredAnswerMetric().evaluate(result)
    assert scores["structured_output_valid"].value == 1.0
    assert scores["uncited_claim_pct"].value == 33.3
    assert scores["claim_unsupported_number_count"].value == 2.0  # 0.05 mm (wrong fact) + 40 Nm (no fact)


def test_structured_metric_handles_invalid_and_absent_output():
    assert StructuredAnswerMetric().evaluate(_structured_result([], valid=False))["structured_output_valid"].value == 0
    assert StructuredAnswerMetric().evaluate(make_result())["uncited_claim_pct"].value is None


# --- scorer fixes -------------------------------------------------------------------------

def test_note_brackets_are_not_counted_as_citations():
    check = check_citations("Done [S1] [Coverage gap: no torque] [NOTE: assumption]", ["S1"])
    assert check.faithfulness_pct == 100.0 and len(check.ignored) == 2


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Energy sources isolated; ultimately safe; IEC 132 frame.", []),  # words and frame sizes are not authorities
        ("Per NFPA 70E and NR-35.", ["NFPA 70E", "NR-35"]),
        ("Per NR 12, NR10 and NR-6.", []),  # NR numbers compared by value
    ],
)
def test_fabricated_authorities(answer, expected):
    assert fabricated_authorities(answer, "NR-06 NR-10 NR-12 IEC frame 132 ISO 31000") == expected


def test_numbers_are_compared_by_value():
    assert unfounded_numbers("At 70°C, every 25,000 hours, 0.10 mm.", "70 °C; 25000 h; 0.1 mm") == []
    assert unfounded_numbers("Torque 40 Nm.", "70 °C") == ["40 Nm"]


def test_stored_quantities_reach_the_prompt(knowledge_base):
    facts = {f.source: f for f in knowledge_base.retrieve("How to install this WEG motor").facts}
    assert "Regreasing interval: 25,000 hours" in facts["WEG IOM Manual Table 8.1 (fixture)"].text
