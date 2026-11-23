"""Graph-only diagnostics, ported from the former ``eval.py``.

These checks evaluate the *knowledge graph and its retriever*, not generated
answers, so they live in the graph bounded context rather than in
``safegraph_qa.evaluation`` (which scores ``PipelineResult`` objects from any
pipeline):

* lightweight OOPS!-style structural checks;
* competency questions executed as SPARQL;
* a placeholder ``:genericEquivalentClass`` mapping sanity check;
* a grounding/citation-completeness audit (cited, or explicitly classified);
* an activity-coverage check (constraints no activity tier can ever reach);
* resolution correctness plus precision/recall per question, scored two ways:
  over grounded-tier facts only, and over everything retrieved.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import rdflib
from rdflib import OWL, RDF, RDFS

from safegraph_qa.core.models import Question
from safegraph_qa.graph_retrieval.retrieval import (
    SG,
    assumed_activities,
    classify_fact_tier,
    retrieve,
    scoped_activities,
)

COMPETENCY_QUESTIONS: tuple[tuple[str, str], ...] = (
    (
        "CQ9: Which regulatory constraints apply to a given equipment/activity, traced to a specific NR clause?",
        "SELECT ?rc ?clause WHERE { ?rc a :RegulatoryConstraint ; :sourceClause ?clause . }",
    ),
    (
        "CQ10: For a given SystemElement, what failure modes have been recorded, and which DetectionMethod applies?",
        "SELECT ?element ?mode ?detection WHERE { ?mode a :FailureMode ; :occursIn ?element . "
        "OPTIONAL { ?mode :detectedBy ?detection } }",
    ),
    (
        "CQ11: Which risk assessment method was used to analyze a given risk?",
        "SELECT ?analysis ?risk WHERE { ?analysis a ?methodClass ; :identifiesRisk ?risk . "
        "?methodClass rdfs:subClassOf* :RiskAssessmentMethod . }",
    ),
    (
        "CQ13: For a given Motor, what InstallationActivity steps exist, and which RegulatoryConstraints "
        "apply to that same activity regardless of manufacturer?",
        "SELECT ?motor ?proc WHERE { ?motor a :Motor ; :hasComponent ?comp . "
        "?proc :appliesToComponent ?comp ; :describesActivity :InstallationActivity . }",
    ),
    (
        "CQ14: Do two different manufacturers' manuals both attach the same NR-12 guarding constraint "
        "(or equivalent cross-reference) to their coupling?",
        "SELECT DISTINCT ?mfg WHERE { ?proc :appliesToComponent ?comp ; rdfs:seeAlso ?rc . "
        "?comp a :MotorCoupling . ?motor :hasComponent ?comp ; :manufacturedBy ?mfgUri . "
        "?mfgUri rdfs:label ?mfg . }",
    ),
    (
        "Grounding: does every RegulatoryConstraint's requiresControl (when present) resolve to a real, "
        "typed node -- not a dangling reference?",
        "SELECT ?rc ?ctrl ?type WHERE { ?rc a :RegulatoryConstraint ; :requiresControl ?ctrl . ?ctrl a ?type . }",
    ),
    (
        "Cross-manufacturer convergence: is there a shared FailureMode with FailureCauses from more than "
        "one manufacturer's manual?",
        "SELECT ?mode (COUNT(DISTINCT ?src) AS ?nSources) WHERE { ?cause :givesRiseToEvent ?mode ; "
        ":sourceManual ?src . } GROUP BY ?mode HAVING (COUNT(DISTINCT ?src) > 1)",
    ),
    (
        "Scopes: are there regulatory clauses that define scope (e.g. NR-12 §12.1.1.1) rather than impose "
        "a Requires/Prohibits/Limits obligation directly?",
        "SELECT ?rc ?clause WHERE { ?rc a :RegulatoryConstraint ; :hasPredicate :Scopes ; :sourceClause ?clause . }",
    ),
    (
        "Epistemic status: what kind of claim is each classified node (cited fact, assumption, placeholder, "
        "coverage gap, withheld judgment, pending decision)? One row per status.",
        "SELECT ?status (COUNT(DISTINCT ?node) AS ?n) WHERE { "
        "{ ?node :hasEpistemicStatus ?status } UNION { ?node :levelOfRiskStatus ?status } UNION "
        "{ { ?node :sourceClause ?src } UNION { ?node :sourceManual ?src } "
        "FILTER NOT EXISTS { ?node :hasEpistemicStatus ?any } BIND(:CitedFact AS ?status) } "
        "} GROUP BY ?status",
    ),
    (
        "ISO 45001 hierarchy: how many controls sit at each level of the hierarchy of controls (§8.1.2)?",
        "SELECT ?rank (COUNT(DISTINCT ?c) AS ?n) WHERE { ?c :hierarchyLevel ?l . ?l :hierarchyRank ?rank . } "
        "GROUP BY ?rank",
    ),
    (
        "Prevention hierarchies: which NR priority orders exist, and is every NR level aligned with ISO 45001?",
        "SELECT ?l ?iso WHERE { ?l a :PreventionLevel ; :inHierarchy ?h . "
        "FILTER NOT EXISTS { ?l a :ControlHierarchyLevel } OPTIONAL { ?l :alignedWithISOLevel ?iso } }",
    ),
    (
        "ISO 45001 hazards: which OH&S hazards are recorded, and under which identification factor (§6.1.2.1)?",
        "SELECT ?h ?factor WHERE { ?h a :OHSHazard ; :identifiedUnderFactor ?factor . }",
    ),
    (
        "Pending decisions: which merges and cross-layer links still await a reviewer's authorization?",
        "SELECT ?decision ?label WHERE { ?decision :hasEpistemicStatus :PendingAuthorization ; rdfs:label ?label . }",
    ),
)

_SPARQL_PREFIXES = (
    "PREFIX : <http://safegraph.example.org/ontology#>\n"
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
)

CITABLE_CLASSES = (SG.Control, SG.MaintenanceProcedure, SG.Hazard, SG.RegulatoryConstraint)
SOURCE_PROPERTIES = (SG.sourceManual, SG.sourceClause)

_NR_GOLD = frozenset({
    # ontology 0.5: NR-01 scope and priority order (scoped activity), NR-10 elimination
    # by de-energization and its upkeep, NR-12 safety systems and emergency stop (placeholders)
    "NR-01 §1.2.1", "NR-01 §1.4.1(g)", "NR-01 §1.4.3-1.4.3.1", "NR-10 §10.5.1", "NR-10 §10.13.2",
    "NR-10 §10.13.3", "NR-12 §12.5.1-12.5.1.1", "NR-12 §12.6.1-12.6.2",
    "NR-10 §10.13.1", "NR-10 §10.6.1-10.6.1.1", "NR-10 §10.6.5", "NR-10 §10.7.11",
    "NR-12 §12.1.1.1", "NR-12 §12.3.2", "NR-12 §12.5.9-12.5.9.1", "NR-12 §12.13.1",
    "NR-12 §12.13.2(a)", "NR-20 §20.8.1-20.8.2",
})

# Hand-labeled grounded-tier citations per manufacturer, after the NR expansion
# to 30 constraints. Small on purpose: a known-correct answer, not a benchmark.
MOTOR_GROUNDED_GOLD: dict[str, frozenset[str]] = {
    "WEG S.A.": _NR_GOLD | {
        "WEG IOM Manual §3 SAFETY INSTRUCTIONS", "WEG IOM Manual §6.9", "WEG IOM Manual §6.4",
        "WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT", "WEG IOM Manual §8.2.1, Table 8.1",
        "NR-12 §12.11.1",
    },
    "ABB": _NR_GOLD | {
        "ABB manual §2 Safety considerations", "ABB manual §4.5",
        "ABB manual §4.6 Mounting and alignment of the motor",
        "ABB manual §7 Maintenance (opening WARNING)", "ABB manual §7.2.1, Table 7.1",
        "NR-12 §12.11.1",  # grounded for ABB since ontology 0.3 (:implementsRequirementOf)
    },
}

PASS_THRESHOLD = 0.95


def _local_name(uri: rdflib.term.Node) -> str:
    return str(uri).split("#")[-1]


def check_ontology_structure(g: rdflib.Graph) -> dict[str, list[str]]:
    """Homemade OOPS!-style checks: missing labels, missing domain/range, unused classes.

    ``unused_classes`` is expected for schema classes that later data layers
    will populate (RiskCriteria, RiskOwner, Stakeholder, ...).
    """
    # Anonymous classes (owl:unionOf domains) are expressions, not named classes: no label expected.
    classes = [c for c in g.subjects(RDF.type, OWL.Class) if not isinstance(c, rdflib.BNode)]
    properties = [p for t in (OWL.ObjectProperty, OWL.DatatypeProperty) for p in g.subjects(RDF.type, t)]
    return {
        "missing_label": [_local_name(c) for c in classes if (c, RDFS.label, None) not in g],
        "missing_domain_or_range": [
            _local_name(p) for p in properties if (p, RDFS.domain, None) not in g or (p, RDFS.range, None) not in g
        ],
        "unused_classes": [_local_name(c) for c in classes if not list(g.subjects(RDF.type, c))],
    }


@dataclass(frozen=True)
class CompetencyQuestionResult:
    """Outcome of one competency question."""

    question: str
    rows: int
    status: str
    error: str | None = None


def run_competency_questions(g: rdflib.Graph) -> list[CompetencyQuestionResult]:
    """Executes every competency question; query errors are reported, not raised."""
    results = []
    for question, query in COMPETENCY_QUESTIONS:
        try:
            rows = len(list(g.query(_SPARQL_PREFIXES + query)))
        except Exception as exc:  # noqa: BLE001 -- report, don't crash the whole audit
            results.append(CompetencyQuestionResult(question, 0, "QUERY ERROR", str(exc)))
            continue
        status = "PASS (data present)" if rows else "SCHEMA OK, NO INSTANCE DATA YET"
        results.append(CompetencyQuestionResult(question, rows, status))
    return results


def check_generic_equivalent_mappings(g: rdflib.Graph) -> list[dict[str, str]]:
    """Confirms every placeholder ``:genericEquivalentClass`` target has a real instance.

    Regression check for the bug where NR-12 §12.13.1 pointed at a placeholder
    no retrieval tier matched, so it silently never surfaced.
    """
    results = []
    for placeholder in set(g.subjects(SG.genericEquivalentClass, None)):
        for target_class in g.objects(placeholder, SG.genericEquivalentClass):
            has_real_instance = any(inst != placeholder for inst in g.subjects(RDF.type, target_class))
            results.append({
                "placeholder": _local_name(placeholder),
                "target_class": _local_name(target_class),
                "status": "OK -- real instance exists" if has_real_instance
                else "DEAD MAPPING -- no real instance of this class yet",
            })
    return results


def grounding_completeness(g: rdflib.Graph) -> dict[str, object]:
    """Fraction of citable instances that carry a source citation.

    This is the ceiling on how grounded any answer drawn from the graph can be.
    Uncited instances are split into those with an explicit
    ``:hasEpistemicStatus`` (e.g. ``:Placeholder``: uncited on purpose) and
    those with neither, which are the real defects.
    """
    instances = list(dict.fromkeys(i for cls in CITABLE_CLASSES for i in g.subjects(RDF.type, cls)))
    uncited = [i for i in instances if not any((i, p, None) in g for p in SOURCE_PROPERTIES)]
    cited = len(instances) - len(uncited)
    return {
        "total_citable_instances": len(instances),
        "with_source": cited,
        "completeness_pct": round(100 * cited / len(instances), 1) if instances else None,
        "missing_source": [_local_name(i) for i in uncited],
        "uncited_with_explicit_status": {
            _local_name(i): _local_name(status)
            for i in uncited for status in g.objects(i, SG.hasEpistemicStatus)
        },
        "unclassified": [_local_name(i) for i in uncited if (i, SG.hasEpistemicStatus, None) not in g],
    }


def check_activity_coverage(g: rdflib.Graph) -> list[dict[str, str]]:
    """Activities named by constraints that no retrieval tier can reach.

    A constraint on an activity that is neither assumed (``:FlaggedAssumption``)
    nor scoped by a cited clause (``:SupersededAssumption``) is only retrieved
    if another tier (a direct link or a placeholder mapping) catches it. The
    same kind of silent omission as the old NR-12 §12.13.1 placeholder bug.
    """
    reachable = set(assumed_activities(g)) | set(scoped_activities(g))
    results = []
    for constraint in g.subjects(RDF.type, SG.RegulatoryConstraint):
        for activity in g.objects(constraint, SG.appliesToActivity):
            if activity not in reachable:
                clause = str(g.value(constraint, SG.sourceClause) or _local_name(constraint))
                results.append({"constraint": clause, "activity": _local_name(activity)})
    return sorted(results, key=lambda r: (r["activity"], r["constraint"]))


@dataclass(frozen=True)
class ResolutionCheck:
    """Resolution correctness and retrieval precision/recall for one question.

    Two precision values are reported side by side, by design:

    * ``precision`` scores grounded-tier facts only -- what the graph asserts
      about this motor;
    * ``precision_all`` scores everything retrieved, including assumption- and
      context-tier facts the retriever includes on purpose (favoring recall in
      a safety setting). It is the measured cost of that policy, not an error.

    Recall is the same under both (gold facts are all grounded).
    """

    question: Question
    status: str
    resolved_manufacturer: str | None
    precision: float | None = None
    precision_all: float | None = None
    recall: float | None = None
    missed: frozenset[str] = field(default_factory=frozenset)
    unexpected: frozenset[str] = field(default_factory=frozenset)
    assumption_count: int = 0
    context_count: int = 0


def check_resolution(g: rdflib.Graph, questions: Iterable[Question],
                     gold: dict[str, frozenset[str]] = MOTOR_GROUNDED_GOLD) -> list[ResolutionCheck]:
    """Checks each question resolves to its expected manufacturer and scores retrieval.

    Questions with ``expected_manufacturer=None`` pass when no single
    manufacturer resolves: nothing, or (for a question that compares
    manufacturers) two or more.
    """
    return [_check_one(g, q, gold) for q in questions]


def _check_one(g: rdflib.Graph, question: Question, gold: dict[str, frozenset[str]]) -> ResolutionCheck:
    result = retrieve(g, question.text)
    resolved = result.manufacturer
    expected = question.expected_manufacturer

    if expected is None:
        if resolved is None:
            status = "PASS (correctly unresolved)"
        elif question.compares_manufacturers and len(result.manufacturers) > 1:
            status = f"PASS (comparison: {', '.join(result.manufacturers)})"
        else:
            status = f"FAIL (expected no single manufacturer, got {', '.join(result.manufacturers) or resolved!r})"
        return ResolutionCheck(question, status, resolved)
    if resolved != expected:
        return ResolutionCheck(question, f"FAIL (expected {expected!r}, got {resolved!r})", resolved)

    tiers = [classify_fact_tier(f) for f in result.facts]
    grounded = [f for f, tier in zip(result.facts, tiers, strict=True) if tier == "grounded"]
    retrieved = {f.source for f in grounded}
    retrieved_all = {f.source for f in result.facts}
    gold_sources = gold.get(expected, frozenset())
    hits = retrieved & gold_sources
    precision = len(hits) / len(retrieved) if retrieved else 0.0
    precision_all = len(retrieved_all & gold_sources) / len(retrieved_all) if retrieved_all else 0.0
    recall = len(hits) / len(gold_sources) if gold_sources else 0.0
    passed = precision >= PASS_THRESHOLD and recall >= PASS_THRESHOLD
    return ResolutionCheck(
        question=question,
        status="PASS" if passed else f"REVIEW (precision={precision:.2f}, recall={recall:.2f})",
        resolved_manufacturer=resolved,
        precision=round(precision, 2),
        precision_all=round(precision_all, 2),
        recall=round(recall, 2),
        missed=frozenset(gold_sources - retrieved),
        unexpected=frozenset(retrieved - gold_sources),
        assumption_count=tiers.count("assumption"),
        context_count=tiers.count("context"),
    )


def render_diagnostics(g: rdflib.Graph, questions: Sequence[Question]) -> str:
    """Runs every diagnostic and renders a plain-text report."""
    lines: list[str] = []

    def heading(title: str) -> None:
        lines.extend(["", "=" * 70, title, "=" * 70])

    heading("1. ONTOLOGY STRUCTURAL CHECK (OOPS!-style, homemade)")
    for kind, found in check_ontology_structure(g).items():
        lines.append(f"{kind}: {len(found)} found")
        if found and kind != "unused_classes":
            lines.append(f"  {found}")
    lines.append("  (unused_classes is EXPECTED for schema classes not yet populated by data)")

    heading("2. COMPETENCY QUESTION TEST SUITE")
    for cq in run_competency_questions(g):
        lines.append(f"[{cq.status}] ({cq.rows} rows) {cq.question}")
        if cq.error:
            lines.append(f"  ERROR: {cq.error}")

    heading("2b. PLACEHOLDER-EQUIPMENT MAPPING SANITY CHECK")
    for mapping in check_generic_equivalent_mappings(g):
        lines.append(f"[{mapping['status']}] {mapping['placeholder']} -> {mapping['target_class']}")

    heading("2c. ACTIVITY COVERAGE (constraints motor questions never reach)")
    uncovered = check_activity_coverage(g)
    if not uncovered:
        lines.append("OK -- every activity named by a constraint is either assumed or scoped in the graph")
    else:
        lines.append("  Reached only by regulatory questions (no manufacturer named). Expected for activities the")
        lines.append("  graph deliberately does not assume for motor work; a constraint here by accident is a defect.")
    for item in uncovered:
        lines.append(f"[REGULATORY QUESTIONS ONLY] {item['constraint']} -> activity {item['activity']}")

    heading("3. GROUNDING / CITATION-COMPLETENESS AUDIT")
    audit = grounding_completeness(g)
    lines.append(f"Citable instances: {audit['total_citable_instances']}, "
                 f"with source: {audit['with_source']} ({audit['completeness_pct']}%)")
    if audit["uncited_with_explicit_status"]:
        lines.append(f"Uncited on purpose (explicit status): {audit['uncited_with_explicit_status']}")
    if audit["unclassified"]:
        lines.append(f"UNCLASSIFIED (no source, no status -- fix these): {audit['unclassified']}")

    heading("4. RESOLUTION + PRECISION/RECALL (grounded-only and all-retrieved, reported together)")
    for check in check_resolution(g, questions):
        lines.append(f"[{check.status}] {check.question.id}: {check.question.text}")
        if check.precision is not None:
            lines.append(f"  precision(grounded)={check.precision} precision(all retrieved)={check.precision_all} "
                         f"recall={check.recall} "
                         f"({check.assumption_count} assumption-tier, {check.context_count} context-tier facts)")
        if check.missed:
            lines.append(f"  MISSED (in gold, not retrieved): {sorted(check.missed)}")
        if check.unexpected:
            lines.append(f"  UNEXPECTED (retrieved, not in gold -- may be a gold-set gap): {sorted(check.unexpected)}")
        if check.question.note:
            lines.append(f"  NOTE: {check.question.note}")
    return "\n".join(lines).lstrip("\n")
