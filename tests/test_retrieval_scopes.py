"""Manufacturer matching, multi-manufacturer comparisons and the regulatory-only path."""

import pytest

from safegraph_qa.core.models import Question
from safegraph_qa.evaluation.metrics import ManufacturerTargetingMetric
from safegraph_qa.graph_retrieval.diagnostics import check_resolution
from safegraph_qa.graph_retrieval.retrieval import REGULATORY_ONLY_REASON, classify_fact_tier, match_manufacturers
from safegraph_qa.pipelines.graph_rag import GraphRagPipeline, build_messages, fact_to_evidence
from tests.conftest import FakeChatModel, make_result


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Install my A.B.B. motor", ["ABB"]),
        ("How do I install a Weg motr", ["WEG S.A."]),
        ("Compare ABB and WEG", ["ABB", "WEG S.A."]),  # order of appearance
        ("Norwegian crabbing boats", []),  # whole words only
    ],
)
def test_manufacturer_matching(knowledge_base, query, expected):
    assert match_manufacturers(knowledge_base.graph, query)[0] == expected


def test_comparison_retrieves_both_motors_and_tags_their_facts(knowledge_base):
    result = knowledge_base.retrieve("Compare the WEG and ABB motors")
    assert result.manufacturers == ["WEG S.A.", "ABB"] and result.scope == "motor"
    owners = {f.extra.get("manufacturer") for f in result.facts}
    assert {"WEG S.A.", "ABB"} <= owners
    assert len({(f.section, f.text, f.source) for f in result.facts}) == len(result.facts)  # no duplicates
    evidence = [fact_to_evidence(f, result.manufacturer) for f in result.facts]
    assert {e.metadata.get("manufacturer") for e in evidence} >= {"weg", "abb"}
    prompt = build_messages("Compare the WEG and ABB motors", result)[1].content
    assert "[WEG S.A.] " in prompt and "[ABB] " in prompt and "never transfer" in prompt


def test_named_nr_without_a_motor_gets_that_nrs_clauses_and_known_gaps(knowledge_base):
    result = knowledge_base.retrieve("What maintenance does NR-12 require?")
    assert result.scope == "regulatory" and result.motor_label is None
    assert {f.source for f in result.facts} == {"NR-12 §12.1.1.1", "NR-12 §12.13.1"}
    assert all(REGULATORY_ONLY_REASON in f.included_because and classify_fact_tier(f) == "grounded"
               for f in result.facts)
    assert any("Only part of NR-12" in gap for gap in result.coverage_gaps)
    prompt = build_messages("What maintenance does NR-12 require?", result)[1].content
    assert "SCOPE: regulatory question" in prompt and "NR-12 §12.13.1" in prompt


def test_regulatory_intent_without_an_nr_gets_every_clause(knowledge_base):
    result = knowledge_base.retrieve("Who must provide PPE to workers?")
    assert result.scope == "regulatory" and len(result.facts) == 5


def test_an_nr_missing_from_the_graph_is_reported_not_ignored(knowledge_base):
    result = knowledge_base.retrieve("What does NR-35 require?")
    assert result.scope == "regulatory" and result.facts == []
    assert any("No clause of NR-35" in gap for gap in result.coverage_gaps)
    assert "RETRIEVED FACTS: none" in build_messages("What does NR-35 require?", result)[1].content


def test_non_regulatory_question_without_a_known_manufacturer_still_resolves_to_nothing(knowledge_base):
    result = knowledge_base.retrieve("How do I install a Siemens motor")
    assert result.scope == "none" and result.facts == []
    assert "could not match the question" in build_messages("x", result)[1].content.lower()


def test_pipeline_records_scope_and_manufacturers(knowledge_base):
    result = GraphRagPipeline(knowledge_base, FakeChatModel()).answer(Question("Compare WEG and ABB"))
    assert result.metadata["retrieval_scope"] == "motor"
    assert result.metadata["manufacturers"] == ["WEG S.A.", "ABB"]


def test_comparison_questions_are_not_flagged_for_citing_two_manufacturers():
    from safegraph_qa.core.models import Evidence

    evidence = [Evidence("W1", "w", metadata={"manufacturer": "weg"}),
                Evidence("A1", "a", metadata={"manufacturer": "abb"})]
    single = make_result(answer="x [W1] [A1]", evidence=evidence)
    compare = make_result(answer="x [W1] [A1]", evidence=evidence,
                          question=Question("Compare", compares_manufacturers=True))
    assert ManufacturerTargetingMetric().evaluate(single)["cross_manufacturer_citation"].value == 1.0
    assert ManufacturerTargetingMetric().evaluate(compare)["cross_manufacturer_citation"].value is None


def test_resolution_diagnostics_accept_comparisons(knowledge_base):
    checks = check_resolution(knowledge_base.graph, [
        Question("Compare WEG and ABB", compares_manufacturers=True),
        Question("Compare WEG and ABB"),
    ])
    assert checks[0].status.startswith("PASS (comparison")
    assert checks[1].status.startswith("FAIL")


def test_prompts_require_a_direct_answer_to_safety_questions():
    from safegraph_qa.pipelines import graph_rag, structured, vector_rag

    for prompt in (graph_rag.SYSTEM_PROMPT, vector_rag.SYSTEM_PROMPT):
        assert "answer that question" in prompt and "language of the user's question" in prompt
    assert "the FIRST claim must be a" in structured.STRUCTURED_OUTPUT_RULES


def test_prompts_forbid_turning_a_gap_into_a_claim_about_the_regulation(knowledge_base):
    from safegraph_qa.pipelines import graph_rag, vector_rag

    for prompt in (graph_rag.SYSTEM_PROMPT, vector_rag.SYSTEM_PROMPT):
        assert "never a fact about the world" in prompt
    result = knowledge_base.retrieve("What does NR-12 require for emergency stops?")
    assert "not that the regulation lacks it" in build_messages("q", result)[1].content


def test_epistemic_statuses_reach_the_prompt(knowledge_base):
    """Withheld judgments and pending decisions are stated in the facts the model sees (real graph)."""
    from pathlib import Path

    from safegraph_qa.graph_retrieval.retrieval import FMEA_SECTION, GraphKnowledgeBase

    real = GraphKnowledgeBase.from_directory(Path(__file__).parents[1])
    result = real.retrieve("Compare the WEG and ABB belt drives")
    fmea = [f.text for f in result.facts if f.section == FMEA_SECTION]
    assert all("deliberately not assessed" in t for t in fmea)
    assert sum("pending reviewer authorization" in t for t in fmea) == 2  # the merged belt-tension mode, both sides
    prompt = build_messages("q", result)[1].content
    assert "construction decision pending reviewer authorization]" in prompt  # pending cross-layer links flagged
    assert "deliberately not assessed" in prompt


def test_controls_carry_their_iso45001_hierarchy_level():
    """Ontology 0.4: every control fact states its hierarchy level and that the placement is unreviewed."""
    from pathlib import Path

    from safegraph_qa.graph_retrieval.retrieval import GraphKnowledgeBase, graph_corpus_text

    real = GraphKnowledgeBase.from_directory(Path(__file__).parents[1])
    controls = [f.text for f in real.retrieve("How do I install the ABB motor?").facts
                if f.section.startswith(("Safety Control", "Installation/Maintenance Step"))]
    assert controls and all("ISO 45001 hierarchy of controls:" in t for t in controls)
    assert all("pending reviewer authorization" in t for t in controls)
    assert "ISO 45001:2018 §8.1.2" in graph_corpus_text(real.graph)  # a formalized standard is not "fabricated"


def test_ontology_05_prevention_hierarchies_and_relevance_ranking():
    """NR priority orders are in the graph, aligned with ISO 45001; big scopes keep the relevant clauses."""
    from pathlib import Path

    from safegraph_qa.graph_retrieval.retrieval import (
        MAX_ASSUMPTION_FACTS,
        MAX_REGULATORY_FACTS,
        GraphKnowledgeBase,
        classify_fact_tier,
    )

    real = GraphKnowledgeBase.from_directory(Path(__file__).parents[1])
    ppe = real.retrieve("Must the organization supply PPE to workers free of charge?")  # lexical ranking
    sources = {f.source for f in ppe.facts}
    assert len(ppe.facts) <= MAX_REGULATORY_FACTS and "NR-06 §6.5.1(c)" in sources
    assert {"NR-01 §1.4.1(g)", "NR-12 §12.1.8"} <= sources  # priority orders are always kept
    assert any("judged less relevant" in gap for gap in ppe.coverage_gaps)
    nr10 = real.retrieve("What does NR-10 require before an installation is treated as de-energized?")
    assert len([f for f in nr10.facts if f.source.startswith("NR-10")]) == 24  # a named NR is never trimmed
    weg = real.retrieve("Do NR-10's training and authorization requirements apply to installing the WEG motor?")
    assumed = [f for f in weg.facts if classify_fact_tier(f) == "assumption"]
    assert len(assumed) == MAX_ASSUMPTION_FACTS and any("§10.9" in f.source for f in assumed)
    lockout = next(f for f in weg.facts if f.source == "NR-10 §10.13.1")
    assert "[Measure: elimination, level 1 of 5 (unreviewed).]" in lockout.text
