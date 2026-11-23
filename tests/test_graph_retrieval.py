from safegraph_qa.core.models import Question
from safegraph_qa.graph_retrieval.diagnostics import (
    check_generic_equivalent_mappings,
    check_ontology_structure,
    check_resolution,
    grounding_completeness,
    run_competency_questions,
)
from safegraph_qa.graph_retrieval.retrieval import classify_fact_tier, load_graph, resolve_motor


def _by_source(result):
    return {f.source: f for f in result.facts}


def test_resolves_manufacturer_by_first_word(knowledge_base):
    result = knowledge_base.retrieve("How to install this WEG motor")
    assert (result.motor_label, result.manufacturer, result.model) == ("WEG W22 motor", "WEG S.A.", "W22")
    assert ("Motor Coupling", "WEG coupling") in result.components


def test_unknown_manufacturer_reports_gap(knowledge_base):
    result = knowledge_base.retrieve("How do I install a Siemens motor")
    assert result.motor_label is None and result.facts == []
    assert "WEG S.A., ABB" in result.coverage_gaps[0]


def test_two_manufacturers_resolve_to_first_match_only(knowledge_base):
    _, label, _ = resolve_motor(knowledge_base.graph, "Compare the WEG and ABB motors")
    assert label == "WEG S.A."


def test_every_retrieval_tier_fires_with_its_reason(knowledge_base):
    facts = _by_source(knowledge_base.retrieve("How to install this WEG motor"))
    assert facts["WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT"].section.endswith("(installation-specific)")
    assert facts["WEG IOM Manual §6.9"].section == "Known Hazard"
    assert "required control matches" in facts["NR-10 §10.6.5"].included_because
    assert classify_fact_tier(facts["NR-10 §10.13.1"]) == "assumption"
    assert "NR-12 §12.1.1.1's :Scopes" in facts["NR-12 §12.1.1.1"].included_because
    assert ":genericEquivalentClass" in facts["NR-12 §12.13.1"].included_because
    assert classify_fact_tier(facts["WEG IOM Manual §8.2.1, Table 8.1"]) == "context"
    assert "NR-06 §6.1" not in facts


def test_missing_installation_step_is_a_coverage_gap(knowledge_base):
    result = knowledge_base.retrieve("How do I safely maintain my ABB motor")
    assert any("No installation-specific step" in gap for gap in result.coverage_gaps)


def test_load_graph_warns_on_missing_files(tmp_path, caplog):
    assert len(load_graph(tmp_path)) == 0
    assert "Missing graph file" in caplog.text


def test_corpus_text_covers_whole_graph(knowledge_base):
    text = knowledge_base.corpus_text()
    assert "NR-06 §6.1" in text  # present in the graph even though never retrieved for WEG


def test_ontology_structure_checks(knowledge_base):
    issues = check_ontology_structure(knowledge_base.graph)
    assert issues["missing_label"] == ["RiskOwner"]
    assert issues["missing_domain_or_range"] == ["appliesToComponent"]


def test_competency_questions_all_execute(knowledge_base):
    results = run_competency_questions(knowledge_base.graph)
    assert all(r.status != "QUERY ERROR" for r in results)
    assert results[0].rows == 5  # five RegulatoryConstraints in the fixture


def test_placeholder_mapping_and_grounding_audit(knowledge_base):
    assert check_generic_equivalent_mappings(knowledge_base.graph)[0]["status"].startswith("OK")
    assert grounding_completeness(knowledge_base.graph)["completeness_pct"] == 100.0


def test_check_resolution_statuses(knowledge_base):
    gold = {"WEG S.A.": frozenset({"WEG IOM Manual §6.9", "NR-10 §10.6.5", "MISSING"})}
    checks = check_resolution(
        knowledge_base.graph,
        [
            Question("install this WEG motor", expected_manufacturer="WEG S.A."),
            Question("install a Siemens motor"),
            Question("maintain this ABB motor", expected_manufacturer="WEG S.A."),
        ],
        gold=gold,
    )
    weg, siemens, wrong = checks
    assert weg.status.startswith("REVIEW") and weg.recall == round(2 / 3, 2)
    assert "MISSING" in weg.missed and weg.assumption_count == 1 and weg.context_count == 1
    assert siemens.status == "PASS (correctly unresolved)"
    assert wrong.status.startswith("FAIL")
