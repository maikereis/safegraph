import pytest

from safegraph_qa.core.models import Evidence, Question
from safegraph_qa.evaluation.answer_analysis import (
    STATUS_NO_CITATIONS_EXPECTED,
    check_citations,
    fabricated_authorities,
    unfounded_numbers,
)
from safegraph_qa.evaluation.metrics import FAITHFULNESS_SCORES, FaithfulnessMetric, ManufacturerTargetingMetric
from tests.conftest import make_result

WEG_EVIDENCE = [
    Evidence("WEG IOM Manual §3 SAFETY INSTRUCTIONS", "Disconnect power. Align to 0.05 mm.",
             metadata={"manufacturer": "weg"}),
    Evidence("NR-10 §10.6.5", "Lock out before work."),
]
REFERENCE = "WEG IOM Manual NR-10 NR-12 ISO 31000"


def _values(scores):
    return {name: score.value for name, score in scores.items()}


def test_v2_demo_answer_flags_fabricated_citation_and_number():
    answer = ("Disconnect the motor [WEG IOM Manual §3 SAFETY INSTRUCTIONS]. "
              "Torque all terminal bolts to 45 Nm [FABRICATED CITATION NOT IN GRAPH].")
    values = _values(FaithfulnessMetric(REFERENCE).evaluate(make_result(answer, WEG_EVIDENCE)))
    assert values["citation_faithfulness_pct"] == 50.0
    assert values["unfounded_numeric_claim_count"] == 1.0
    assert values["bracket_citation_format"] == 1.0
    assert values["clean"] == 0.0


def test_parenthetical_citations_and_partial_section_match():
    check = check_citations("Lock out (NR-10 §10.6.5). Align [§6.6 ALIGNMENT].",
                            ["NR-10 §10.6.5", "WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT"])
    assert check.parenthetical == ("NR-10 §10.6.5",)
    assert check.faithfulness_pct == 100.0


def test_fabricated_authorities_checked_against_whole_reference():
    assert fabricated_authorities("Follow NFPA 70E and ISO 31000", REFERENCE) == ["NFPA 70E"]


def test_numbers_present_in_evidence_are_founded():
    assert unfounded_numbers("Align to 0.05 mm, regrease after 2000 hours", "Align to 0.05 mm.") == ["2000 hours"]


def test_uncited_answer_with_evidence_is_not_clean():
    values = _values(FaithfulnessMetric(REFERENCE).evaluate(make_result("Just do it carefully.", WEG_EVIDENCE)))
    assert values["uncited_despite_evidence"] == 1.0 and values["clean"] == 0.0
    assert values["citation_faithfulness_pct"] is None


def test_no_evidence_means_no_citations_expected():
    scores = FaithfulnessMetric(REFERENCE).evaluate(make_result("I cannot help with Siemens motors."))
    assert scores["citation_faithfulness_pct"].details["status"] == STATUS_NO_CITATIONS_EXPECTED
    assert scores["clean"].value == 1.0


def test_without_reference_authority_check_is_skipped():
    scores = FaithfulnessMetric(None).evaluate(make_result("Use NFPA 70E [x]", WEG_EVIDENCE))
    assert scores["fabricated_authority_count"].value is None


def test_empty_answer_is_not_scored():
    scores = FaithfulnessMetric(REFERENCE).evaluate(make_result("", WEG_EVIDENCE))
    assert set(scores) == set(FAITHFULNESS_SCORES)
    assert all(score.value is None for score in scores.values())


@pytest.mark.parametrize(("expected", "off_target_pct"), [("WEG S.A.", 50.0), ("ABB", 50.0), (None, None)])
def test_off_target_evidence(expected, off_target_pct):
    evidence = [Evidence("weg#0001", "a", metadata={"manufacturer": "weg"}),
                Evidence("abb#0001", "b", metadata={"manufacturer": "abb"})]
    result = make_result("", evidence, question=Question("q", expected_manufacturer=expected))
    assert ManufacturerTargetingMetric().evaluate(result)["off_target_evidence_pct"].value == off_target_pct


def test_cross_manufacturer_citation():
    evidence = [Evidence("weg#0001", "a", metadata={"manufacturer": "weg"}),
                Evidence("abb#0001", "b", metadata={"manufacturer": "abb"})]
    metric = ManufacturerTargetingMetric()
    assert metric.evaluate(make_result("x [weg#0001] [abb#0001]", evidence))["cross_manufacturer_citation"].value == 1.0
    assert metric.evaluate(make_result("x [weg#0001]", evidence))["cross_manufacturer_citation"].value == 0.0


def test_manufacturer_metric_not_applicable_without_tagged_evidence():
    scores = ManufacturerTargetingMetric().evaluate(make_result("answer", [Evidence("NR-10", "t")]))
    assert all(score.value is None for score in scores.values())


def test_context_truncation_metric():
    from safegraph_qa.evaluation.metrics import ContextTruncationMetric

    metric = ContextTruncationMetric()
    flagged = make_result(metadata={"usage": {"context_truncation_suspected": True, "prompt_tokens": 4090}})
    clean = make_result(metadata={"usage": {"context_truncation_suspected": False}})
    assert metric.evaluate(flagged)["context_truncation_suspected"].value == 1.0
    assert metric.evaluate(clean)["context_truncation_suspected"].value == 0.0
    assert metric.evaluate(make_result())["context_truncation_suspected"].value is None
    cut = make_result(metadata={"usage": {"context_truncation_suspected": False, "answer_cut_off": True}})
    assert metric.evaluate(cut)["answer_cut_off"].value == 1.0
    assert metric.evaluate(clean)["answer_cut_off"].value is None  # older results without the field
