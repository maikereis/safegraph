"""Behavior that depends on ontology 0.3: graph-held assumptions, motor-scoped
FMEA risks, epistemic-status-aware audits and two-way precision."""

import rdflib
from rdflib import OWL, RDF, RDFS, BNode
from rdflib.collection import Collection

from safegraph_qa.core.models import Question
from safegraph_qa.graph_retrieval.diagnostics import (
    check_activity_coverage,
    check_ontology_structure,
    check_resolution,
    grounding_completeness,
)
from safegraph_qa.graph_retrieval.retrieval import (
    INST,
    SG,
    assumed_activities,
    classify_fact_tier,
    retrieve,
    scoped_activities,
)


def _copy(graph):
    copy = rdflib.Graph()
    for triple in graph:
        copy.add(triple)
    return copy


def test_assumptions_and_scopes_are_read_from_the_graph(knowledge_base):
    g = knowledge_base.graph
    assert assumed_activities(g) == {INST.ElectricalMaintenanceService}
    assert scoped_activities(g) == {SG.InstallationActivity: "NR-12 §12.1.1.1"}


def test_removing_an_assumption_from_the_graph_removes_its_facts(knowledge_base):
    g = _copy(knowledge_base.graph)
    g.remove((INST.Assumption_ElectricalService, None, None))
    sources = {f.source for f in retrieve(g, "How to install this WEG motor").facts}
    assert "NR-10 §10.13.1" not in sources  # assumption-tier fact gone with its assumption
    assert "NR-12 §12.1.1.1" in sources  # scoped tier unaffected


def test_scoped_activity_fact_is_grounded_and_names_its_clause(knowledge_base):
    facts = {f.source: f for f in knowledge_base.retrieve("How to install this WEG motor").facts}
    fact = facts["NR-12 §12.1.1.1"]
    assert classify_fact_tier(fact) == "grounded"
    assert "NR-12 §12.1.1.1's :Scopes" in fact.included_because


def test_fmea_tier_never_pulls_another_manufacturers_risk(knowledge_base):
    facts = knowledge_base.retrieve("How to install this WEG motor").facts
    fmea_sources = {f.source for f in facts if classify_fact_tier(f) == "context"}
    assert fmea_sources == {"WEG IOM Manual §8.2.1, Table 8.1"}  # not "ABB manual §4.7"


def test_activity_coverage_flags_unreachable_activities(knowledge_base):
    assert check_activity_coverage(knowledge_base.graph) == [
        {"constraint": "NR-06 §6.1", "activity": "UnrelatedActivity"}
    ]


def test_grounding_audit_separates_placeholders_from_defects(knowledge_base):
    g = _copy(knowledge_base.graph)
    g.add((INST.Placeholder_Ctrl, RDF.type, SG.Control))
    g.add((INST.Placeholder_Ctrl, SG.hasEpistemicStatus, SG.Placeholder))
    g.add((INST.Orphan_Ctrl, RDF.type, SG.Control))
    audit = grounding_completeness(g)
    assert audit["uncited_with_explicit_status"] == {"Placeholder_Ctrl": "Placeholder"}
    assert audit["unclassified"] == ["Orphan_Ctrl"]


def test_union_domain_classes_are_not_reported_as_unlabeled(knowledge_base):
    g = _copy(knowledge_base.graph)
    union = BNode()
    g.add((union, RDF.type, OWL.Class))
    Collection(g, members := BNode(), [SG.Motor, SG.Bearing])
    g.add((union, OWL.unionOf, members))
    g.add((SG.sourceManual, RDFS.domain, union))
    assert check_ontology_structure(g)["missing_label"] == ["RiskOwner"]


def test_precision_reported_both_ways(knowledge_base):
    gold = {"WEG S.A.": frozenset({"WEG IOM Manual §6.9", "NR-10 §10.6.5"})}
    (check,) = check_resolution(
        knowledge_base.graph, [Question("install this WEG motor", expected_manufacturer="WEG S.A.")], gold=gold
    )
    assert check.precision_all is not None
    assert check.precision_all < check.precision  # assumption/context facts lower the all-retrieved score
