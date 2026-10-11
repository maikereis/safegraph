"""SafeGraph knowledge-graph retrieval (rdflib).

Loads the four SafeGraph ``.ttl`` files and, given a natural-language query,
resolves which motor is being asked about and gathers every fact the graph
has about it: components, safety controls, installation/maintenance
procedures, hazards, applicable NR-06/10/12/20 constraints, and FMEA risks.

Nothing here hardcodes "WEG" or "ABB": manufacturers are discovered from the
graph's own ``:Manufacturer`` instances and matched against the query text.

Retrieval is motor-scoped, not query-scoped: every question about a given
motor gets the same fact set.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import rdflib
from rdflib import RDF, RDFS, Namespace
from rdflib.term import Node

from safegraph_qa.core.models import manufacturer_key

logger = logging.getLogger(__name__)

SG = Namespace("http://safegraph.example.org/ontology#")
INST = Namespace("http://safegraph.example.org/instances#")

GRAPH_FILES: tuple[str, ...] = (
    "data/ontology/safegraph-risk-ontology.ttl",
    "data/ontology/nr-pilot-constraints.ttl",
    "data/ontology/weg-pilot-instances.ttl",
    "data/ontology/abb-pilot-instances.ttl",
    "data/ontology/iso45001-classification.ttl",  # ontology 0.4: ISO 45001 hierarchy of controls, OH&S hazards
)

# Which generic activities motor work is *assumed* to be an instance of, and
# which former assumptions a cited clause has since resolved, are read from the
# graph's :ModelingAssumption nodes (ontology 0.3, schema §12) -- not hard-coded
# here, so the code and the graph cannot drift apart.

ASSUMPTION_MARKER = "explicit assumption"
PENDING_MARKER = "pending reviewer authorization"
WITHHELD_NOTE = " Level of risk: deliberately not assessed (requires a safety engineer)."
MERGE_NOTE = (" Both WEG and ABB warn about this failure mode; treating their warnings as one failure mode is a"
              f" construction decision {PENDING_MARKER}.")
DIRECT_REASON = "directly tied to this motor or one of its components"
FMEA_REASON = "failure mode occurs in one of this motor's retrieved components"
FMEA_SECTION = "Known Failure Risk (why this step matters)"


@dataclass
class Fact:
    """One retrieved, citable fact.

    Attributes:
        section: Prompt section heading the fact belongs under.
        text: The fact's content.
        source: Exact citation (manual section or NR clause).
        included_because: Why retrieval pulled the fact in; assumption-tier
            facts contain ``ASSUMPTION_MARKER``.
        extra: Reserved for retriever-specific details.
    """

    section: str
    text: str
    source: str
    included_because: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Everything the graph returned for one query.

    Attributes:
        motor_label: Label of the resolved motor, or ``None`` if unresolved.
        manufacturer: Label of the matched manufacturer, or ``None``.
        model: The motor's model designation, if recorded.
        components: ``(class_label, instance_label)`` pairs.
        facts: Retrieved facts across all tiers.
        coverage_gaps: Things the graph could not find, for the prompt.
        manufacturers: Every manufacturer the question named, in the order
            named; more than one when the question compares manufacturers.
        scope: ``"motor"`` (one or more motors resolved), ``"regulatory"``
            (no motor, but a regulatory question answered from NR clauses
            alone) or ``"none"`` (nothing to retrieve).
    """

    motor_label: str | None
    manufacturer: str | None
    model: str | None
    components: list[tuple[str, str]]
    facts: list[Fact]
    coverage_gaps: list[str]
    manufacturers: list[str] = field(default_factory=list)
    scope: str = "motor"


def load_graph(graph_dir: Path) -> rdflib.Graph:
    """Parses the SafeGraph ``.ttl`` files under ``graph_dir``.

    Args:
        graph_dir: Directory containing ``data/ontology/``.

    Returns:
        The merged graph. Missing files are logged, not fatal.
    """
    graph = rdflib.Graph()
    missing = []
    for relative_path in GRAPH_FILES:
        path = graph_dir / relative_path
        if path.exists():
            graph.parse(path, format="turtle")
        else:
            missing.append(relative_path)
    if missing:
        logger.warning("Missing graph file(s), retrieval will be incomplete: %s", missing)
    return graph


def find_manufacturers(g: rdflib.Graph) -> dict[str, Node]:
    """Returns every ``:Manufacturer`` in the graph as ``label -> URI``."""
    manufacturers: dict[str, Node] = {}
    for manufacturer in g.subjects(RDF.type, SG.Manufacturer):
        label = g.value(manufacturer, RDFS.label)
        if label:
            manufacturers[str(label)] = manufacturer
    return manufacturers


_DOTTED_ACRONYM = re.compile(r"\b(?:[a-z]\.){2,}")


def _normalize_query(query: str) -> str:
    """Lower-cases and collapses dotted acronyms ("A.B.B." -> "abb")."""
    return _DOTTED_ACRONYM.sub(lambda m: m.group(0).replace(".", ""), query.lower())


def match_manufacturers(g: rdflib.Graph, query: str) -> tuple[list[str], dict[str, Node]]:
    """Every manufacturer named in ``query``, in the order they appear.

    A manufacturer matches when its full label or its first word ("WEG" for
    "WEG S.A.") appears as a whole word; dotted acronyms are collapsed first,
    so "A.B.B." matches "ABB". Whole-word matching keeps "weg" from matching
    inside "Norwegian".

    Returns:
        ``(matched_labels, all_manufacturers)``.
    """
    normalized = _normalize_query(query)
    manufacturers = find_manufacturers(g)
    hits = []
    for label in manufacturers:
        positions = [
            m.start()
            for key in {manufacturer_key(label), label.lower()}
            for m in re.finditer(rf"(?<!\w){re.escape(key)}(?!\w)", normalized)
        ]
        if positions:
            hits.append((min(positions), label))
    return [label for _, label in sorted(hits)], manufacturers


def resolve_motor(g: rdflib.Graph, query: str) -> tuple[Node | None, str | None, dict[str, Node]]:
    """The first manufacturer named in ``query`` and its motor (see ``match_manufacturers``).

    Returns:
        ``(motor_uri_or_None, matched_manufacturer_label_or_None, all_manufacturers)``.
    """
    labels, manufacturers = match_manufacturers(g, query)
    if not labels:
        return None, None, manufacturers
    motors = list(g.subjects(SG.manufacturedBy, manufacturers[labels[0]]))
    return (motors[0] if motors else None), labels[0], manufacturers


def classify_fact_tier(fact: Fact) -> str:
    """Infers a fact's confidence tier from how it was included.

    Returns:
        ``"assumption"`` for broad-activity fallback facts, ``"context"`` for
        FMEA "why this matters" facts, and ``"grounded"`` for everything else.
        Pragmatic text-based classification: keep in sync with the reasons
        written by ``retrieve``.
    """
    if ASSUMPTION_MARKER in fact.included_because:
        return "assumption"
    if fact.section.startswith("Known Failure Risk"):
        return "context"
    return "grounded"


def graph_corpus_text(g: rdflib.Graph) -> str:
    """Concatenates every citable string in the whole graph.

    Used to decide whether a cited standard is part of the project's sources
    at all, independently of what retrieval surfaced for one query.
    """
    properties = (SG.sourceManual, SG.sourceClause, SG.constraintObjectDescription,
                  SG.description, SG.stepText, SG.sourceNR, SG.sourceStandardClause)
    return " ".join(str(value) for prop in properties for _, _, value in g.triples((None, prop, None)))


def retrieve(g: rdflib.Graph, query: str) -> RetrievalResult:
    """Retrieves what the graph holds for ``query``.

    * One manufacturer named: every fact about its motor.
    * Several named (a comparison): each motor's facts, tagged with their
      manufacturer, merged into one result.
    * None named, but a regulatory question (it names an NR, or asks about
      regulations, requirements or PPE): the matching NR clauses alone,
      with the graph's known coverage gaps for those NRs.
    * Otherwise nothing, and ``coverage_gaps`` explains why.

    Args:
        g: The loaded SafeGraph graph.
        query: The user's question. The pipelines send the question together
            with its English/Portuguese translation, the same bilingual query
            vector retrieval gets, so clauses in either language can match.

    Returns:
        The retrieval result; ``scope`` says which case applied.
    """
    labels, all_manufacturers = match_manufacturers(g, query)
    motors = [
        (label, motor)
        for label in labels
        if (motor := next(iter(g.subjects(SG.manufacturedBy, all_manufacturers[label])), None)) is not None
    ]
    if not motors:
        regulatory = _regulatory_only(g, query)
        if regulatory is not None:
            return regulatory
        available = ", ".join(all_manufacturers) or "(none loaded)"
        gap = (f"Could not match any manufacturer in the knowledge graph to the query. "
               f"Manufacturers available in the graph: {available}.")
        return RetrievalResult(None, None, None, [], [], [gap], scope="none")
    parts = [_retrieve_motor(g, motor, label, query) for label, motor in motors]
    return parts[0] if len(parts) == 1 else _merge_motor_results(parts)


def _merge_motor_results(parts: list[RetrievalResult]) -> RetrievalResult:
    """Combines several motors' results; shared (regulatory) facts appear once."""
    seen: set[tuple[str, str, str]] = set()
    facts = []
    for part in parts:
        for fact in part.facts:
            key = (fact.section, fact.text, fact.source)
            if key not in seen:
                seen.add(key)
                facts.append(fact)
    labels = [p.manufacturer for p in parts if p.manufacturer]
    gaps = [f"The question names {len(parts)} manufacturers ({', '.join(labels)}). Each manufacturer-specific "
            "fact below is tagged with its manufacturer; never transfer one manufacturer's values to another's motor."]
    for part in parts:
        gaps += [f"{part.manufacturer}: {gap}" for gap in part.coverage_gaps]
    return RetrievalResult(
        motor_label=" + ".join(p.motor_label or "?" for p in parts),
        manufacturer=labels[0] if labels else None,
        model="; ".join(f"{p.manufacturer}: {p.model}" for p in parts if p.model) or None,
        components=[(cls, f"{inst} ({p.manufacturer})") for p in parts for cls, inst in p.components],
        facts=facts,
        coverage_gaps=gaps,
        manufacturers=labels,
        scope="motor",
    )


_NR_RE = re.compile(r"\bNR[-\s]?0?(\d{1,2})\b", re.IGNORECASE)
# A question with none of these words and no manufacturer is not answered from NR clauses
# (e.g. "How do I install a Siemens motor"): installation advice needs a modeled motor.
_REGULATORY_INTENT = re.compile(
    r"\b(NRs?|regulat\w*|requirement\w*|requisit\w*|norma\w*|PPE|EPI|law|legal|lei|obrigat\w*|compliance)\b",
    re.IGNORECASE,
)
REGULATORY_ONLY_REASON = "regulatory question with no motor named"


def _nr_of(g: rdflib.Graph, constraint: Node) -> str | None:
    """The constraint's NR ("NR-06"), from ``:sourceNR`` or else from its clause citation."""
    value = g.value(constraint, SG.sourceNR) or g.value(constraint, SG.sourceClause)
    match = _NR_RE.search(str(value)) if value else None
    return f"NR-{int(match.group(1)):02d}" if match else None


def _clause_sort_key(fact: Fact) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", fact.source)]


# Relevance ranking (ontology 0.5). With 71 constraints from 13 NRs, "every clause"
# no longer fits a small model's prompt, so two places keep only the clauses most
# relevant to the question: regulatory questions that name no NR, and the
# assumption tier of motor questions. Matching is lexical; the pipelines bridge
# English and Portuguese by adding a translation of the question to the query.
MAX_REGULATORY_FACTS = 16
MAX_ASSUMPTION_FACTS = 8
_STOPWORD_TEXT = (
    "what which does that this these those with from have will must should could would about into there their "
    "they them then than when where while your mine also only just like apply applies require required "
    "requirement requirements regulation regulations motor quais qual que para com dos das nos nas este esta "
    "isso essa esse deve devem como quem sobre pela pelo entre")
_STOPWORDS = set(_STOPWORD_TEXT.split())


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", _fold(text)) if len(w) >= 3 and w not in _STOPWORDS}


NAMED_NR_BONUS = 2


def _relevance(query_stems: set[str], named_nrs: set[str], fact: Fact) -> int:
    """Relevance of ``fact`` to a question.

    Counts distinct question stems (5 characters) found in the fact or its clause,
    plus a bonus when the question names the fact's NR.
    """
    match = _NR_RE.search(fact.source)
    nr = f"NR-{int(match.group(1)):02d}" if match else ""
    stems = {t[:5] for t in _tokens(f"{fact.text} {fact.source}")}
    return len(query_stems & stems) + (NAMED_NR_BONUS if nr in named_nrs else 0)


def _most_relevant(facts: list[Fact], query: str, limit: int) -> tuple[list[Fact], int]:
    """The ``limit`` facts most relevant to ``query`` (ties keep graph order), and how many were left out."""
    if len(facts) <= limit:
        return facts, 0
    query_stems = {t[:5] for t in _tokens(query)}
    named = {f"NR-{int(n):02d}" for n in _NR_RE.findall(query)}
    ranked = sorted(range(len(facts)), key=lambda i: (-_relevance(query_stems, named, facts[i]), i))
    keep = sorted(ranked[:limit])
    return [facts[i] for i in keep], len(facts) - limit


def _regulatory_only(g: rdflib.Graph, query: str) -> RetrievalResult | None:
    """NR clauses for a question that names no manufacturer, or ``None`` if it is not regulatory.

    A question naming NRs gets every extracted clause of those NRs. One that names
    none gets the scope and priority-order clauses of every NR (the anchors) plus
    the clauses most relevant to the question, up to ``MAX_REGULATORY_FACTS``.
    """
    named = {f"NR-{int(n):02d}" for n in _NR_RE.findall(query)}
    if not named and not _REGULATORY_INTENT.search(query):
        return None
    facts: list[Fact] = []
    anchors: list[Fact] = []
    for constraint in g.subjects(RDF.type, SG.RegulatoryConstraint):
        nr = _nr_of(g, constraint)
        if named and nr not in named:
            continue
        reason = (f"{REGULATORY_ONLY_REASON}: a clause of {nr}, which the question names" if named
                  else f"{REGULATORY_ONLY_REASON}: a candidate clause (the question names no specific NR)")
        new = _regulatory_facts(g, {constraint: reason})
        is_anchor = (constraint, SG.hasPredicate, SG.Scopes) in g or (constraint, SG.establishesHierarchy, None) in g
        (anchors if is_anchor and not named else facts).extend(new)
    left_out = 0
    if not named:
        facts, left_out = _most_relevant(facts, query, max(MAX_REGULATORY_FACTS - len(anchors), 0))
    facts += anchors
    facts.sort(key=_clause_sort_key)
    gaps = ["No motor or manufacturer was named, so manufacturer-specific facts (manual procedures, hazards, "
            "intervals) are not included; only regulatory clauses are."]
    if left_out:
        gaps.append(f"{left_out} further extracted clauses were judged less relevant to the question and are not "
                    "listed; name an NR to see all of its extracted clauses.")
    missing = sorted(named - {_nr_of(g, c) for c in g.subjects(RDF.type, SG.RegulatoryConstraint)})
    if missing:
        gaps.append(f"No clause of {', '.join(missing)} has been extracted into the graph.")
    shown = named or {f"NR-{int(m.group(1)):02d}" for f in facts if (m := _NR_RE.search(f.source))}
    for record in g.subjects(RDF.type, SG.CoverageGapRecord):
        source = str(g.value(record, SG.concernsSource) or "")
        if source.startswith("NR") and any(source.startswith(nr) for nr in shown):
            gaps.append(f"{source}: {g.value(record, SG.description) or _label(g, record)}")
    return RetrievalResult(None, None, None, [], facts, gaps, scope="regulatory")


def _retrieve_motor(g: rdflib.Graph, motor: Node, manufacturer_label: str, query: str = "") -> RetrievalResult:
    """Every fact the graph holds about one motor; its own facts are tagged with its manufacturer.

    Grounded and context facts are always included; assumption-tier clauses are
    limited to the ``MAX_ASSUMPTION_FACTS`` most relevant to ``query``.
    """
    components = list(g.objects(motor, SG.hasComponent))
    linked_items = _items_linked_to_motor(g, motor, components)
    hazards = {item for item in linked_items if SG.Hazard in set(g.objects(item, RDF.type))}

    facts = _control_facts(g, linked_items - hazards)
    facts += _hazard_facts(g, hazards)
    facts += _regulatory_facts(g, _match_regulatory_constraints(g, linked_items, components))
    facts += _failure_risk_facts(g, motor, components)
    assumed = [f for f in facts if ASSUMPTION_MARKER in f.included_because]
    kept, assumed_left_out = _most_relevant(assumed, query, MAX_ASSUMPTION_FACTS)
    facts = [f for f in facts if ASSUMPTION_MARKER not in f.included_because or f in kept]

    coverage_gaps = [] if any(f.section.startswith("Installation") for f in facts) else [
        "No installation-specific step (describesActivity = InstallationActivity) was found for this motor "
        "-- retrieved general safety/maintenance facts instead. The final answer may be incomplete for a "
        "true step-by-step installation sequence."
    ]
    if assumed_left_out:
        coverage_gaps.append(f"{assumed_left_out} further regulatory clauses that apply only under a flagged modeling "
                             "assumption were judged less relevant to the question and are not listed.")
    for fact in facts:
        if fact.included_because in (DIRECT_REASON, FMEA_REASON):
            fact.extra["manufacturer"] = manufacturer_label
    model = g.value(motor, SG.modelDesignation)
    return RetrievalResult(
        motor_label=_label(g, motor),
        manufacturer=manufacturer_label,
        model=str(model) if model else None,
        components=[(_class_label(g, c), _label(g, c)) for c in components],
        facts=facts,
        coverage_gaps=coverage_gaps,
        manufacturers=[manufacturer_label],
        scope="motor",
    )


def _label(g: rdflib.Graph, uri: Node) -> str:
    label = g.value(uri, RDFS.label)
    return str(label) if label else str(uri).split("#")[-1]


def _class_label(g: rdflib.Graph, uri: Node) -> str:
    for rdf_type in g.objects(uri, RDF.type):
        if rdf_type != SG.Motor:
            return _label(g, rdf_type)
    return "Component"


def _text_or_placeholder(value: Node | None, placeholder: str) -> str:
    return str(value) if value else placeholder


def _items_linked_to_motor(g: rdflib.Graph, motor: Node, components: list[Node]) -> set[Node]:
    """Controls, procedures and hazards attached to the motor or its components."""
    items = set(g.subjects(SG.describesEquipment, motor))
    for component in components:
        items |= set(g.subjects(SG.appliesToComponent, component))
    return items


def _control_facts(g: rdflib.Graph, items: set[Node]) -> list[Fact]:
    """Tier 1: controls and maintenance/installation procedures."""
    facts = []
    for item in items:
        types = set(g.objects(item, RDF.type))
        kind = "Installation/Maintenance Step" if SG.MaintenanceProcedure in types else "Safety Control"
        if g.value(item, SG.describesActivity) == SG.InstallationActivity:
            kind += " (installation-specific)"
        text = g.value(item, SG.stepText) or g.value(item, SG.description)
        facts.append(Fact(
            section=kind,
            text=_text_or_placeholder(text, "(no text recorded)") + _quantity_text(g, item) + _hierarchy_text(g, item),
            source=_text_or_placeholder(g.value(item, SG.sourceManual), "(source not recorded)"),
            included_because=DIRECT_REASON,
        ))
    return facts


# Numeric values stored as their own properties rather than in the step text.
# Without this, the model never saw WEG's 25,000-hour regreasing interval: the
# step text only says "at the specified interval".
_QUANTITY_PROPERTIES: tuple[tuple[Node, str], ...] = (
    (SG.regreasingIntervalHours, "Regreasing interval: {} hours of operation."),
    (SG.lubricationLifeHours, "Lubrication life (sealed bearing, not a regreasing interval): {} duty hours."),
)


def _hierarchy_text(g: rdflib.Graph, item: Node) -> str:
    """The control's ISO 45001 hierarchy-of-controls level, with the status of that classification."""
    level = g.value(item, SG.hierarchyLevel)
    if level is None:
        return ""
    rank = g.value(level, SG.hierarchyRank)
    pending = _pending_note(g, item, level)
    return (f" ISO 45001 hierarchy of controls: {_label(g, level).lower()} (level {rank} of 5, 1 = most effective)"
            + ("; this classification is pending reviewer authorization." if pending else "."))


def _quantity_text(g: rdflib.Graph, item: Node) -> str:
    """Renders an item's stored numeric values as sentences appended to its fact text."""
    parts = []
    for prop, template in _QUANTITY_PROPERTIES:
        value = g.value(item, prop)
        if value is not None:
            text = str(value)
            parts.append(template.format(f"{int(text):,}" if text.isdigit() else text))
    return (" " + " ".join(parts)) if parts else ""


def _hazard_facts(g: rdflib.Graph, hazards: set[Node]) -> list[Fact]:
    """Tier 1: hazards tied to the motor or its components."""
    return [
        Fact(
            section="Known Hazard",
            text=_text_or_placeholder(g.value(h, SG.description), "(no text recorded)"),
            source=_text_or_placeholder(g.value(h, SG.sourceManual), "(source not recorded)"),
            included_because=DIRECT_REASON,
        )
        for h in hazards
    ]


def _match_regulatory_constraints(g: rdflib.Graph, linked_items: set[Node], components: list[Node]) -> dict[Node, str]:
    """Matches constraints tier by tier; the first tier to match sets the reason.

    The tier order below is behavior, not style: a constraint matching both
    the broad-activity tier and the installation tier keeps the assumption
    reason because the broad-activity tier runs first.
    """
    constraints = list(g.subjects(RDF.type, SG.RegulatoryConstraint))
    context = _TierContext(
        g, linked_items, _component_classes(g, components), assumed_activities(g), scoped_activities(g)
    )
    reasons: dict[Node, str] = {}
    for tier in (_linked_item_reason, _broad_activity_reason, _scoped_activity_reason, _placeholder_reason):
        for constraint in constraints:
            if constraint not in reasons:
                reason = tier(context, constraint)
                if reason:
                    reasons[constraint] = reason
    return reasons


@dataclass(frozen=True)
class _TierContext:
    g: rdflib.Graph
    linked_items: set[Node]
    component_classes: set[Node]
    assumed_activities: frozenset[Node]
    scoped_activities: dict[Node, str]


def assumed_activities(g: rdflib.Graph) -> frozenset[Node]:
    """Activities motor work is assumed (not stated) to be an instance of.

    Read from ``:ModelingAssumption`` nodes with status ``:FlaggedAssumption``.
    Constraints on these activities are retrieved as assumption-tier facts.
    """
    return frozenset(
        activity
        for assumption in g.subjects(SG.hasEpistemicStatus, SG.FlaggedAssumption)
        if (assumption, RDF.type, SG.ModelingAssumption) in g
        for activity in g.objects(assumption, SG.assumesActivity)
    )


def scoped_activities(g: rdflib.Graph) -> dict[Node, str]:
    """Activities a cited clause has brought into scope, mapped to that clause.

    Read from ``:ModelingAssumption`` nodes with status
    ``:SupersededAssumption``: the assumption has become a stated fact, so
    constraints on the activity are retrieved as grounded.
    """
    scoped: dict[Node, str] = {}
    for assumption in g.subjects(SG.hasEpistemicStatus, SG.SupersededAssumption):
        clause_node = g.value(assumption, SG.supersededBy)
        clause = g.value(clause_node, SG.sourceClause) if clause_node is not None else None
        for activity in g.objects(assumption, SG.assumesActivity):
            scoped[activity] = str(clause) if clause else _label(g, clause_node) if clause_node else "a cited clause"
    return scoped


def _component_classes(g: rdflib.Graph, components: list[Node]) -> set[Node]:
    classes: set[Node] = {SG.Motor}  # the motor itself is always a valid target
    for component in components:
        classes |= set(g.objects(component, RDF.type))
    return classes


def _linked_item_reason(ctx: _TierContext, constraint: Node) -> str | None:
    """Direct link via ``:requiresControl`` or ``rdfs:seeAlso`` either way."""
    g = ctx.g
    required = g.value(constraint, SG.requiresControl)
    if required in ctx.linked_items:
        return f"required control matches a retrieved item ({_label(g, required)})" + _pending_note(g, required,
                                                                                                    constraint)
    for item in ctx.linked_items:
        if (item, RDFS.seeAlso, constraint) in g or (constraint, RDFS.seeAlso, item) in g:
            return f"cross-referenced with a retrieved item ({_label(g, item)})" + _pending_note(g, item, constraint)
    return None


def _pending_note(g: rdflib.Graph, *nodes: Node) -> str:
    """A note when a construction decision linking ``nodes`` awaits a reviewer (epistemic status)."""
    for decision in g.subjects(SG.hasEpistemicStatus, SG.PendingAuthorization):
        if all((decision, SG.concernsNode, node) in g for node in nodes):
            return f" -- the link is a construction decision {PENDING_MARKER}"
    return ""


def _broad_activity_reason(ctx: _TierContext, constraint: Node) -> str | None:
    """Generic-activity match: an explicit modeling assumption recorded in the graph."""
    for activity in ctx.g.objects(constraint, SG.appliesToActivity):
        if activity in ctx.assumed_activities:
            return (
                f"applies to the generic activity '{_label(ctx.g, activity)}', which this "
                f"retrieval treats as broadly covering motor installation work -- "
                f"an {ASSUMPTION_MARKER}, not a fact asserted in the graph"
            )
    return None


def _scoped_activity_reason(ctx: _TierContext, constraint: Node) -> str | None:
    """Constraint on an activity a cited clause brought into scope (a superseded assumption).

    In the pilot graph this is ``:InstallationActivity``, via NR-12 §12.1.1.1's
    ``:Scopes`` statement.
    """
    for activity in ctx.g.objects(constraint, SG.appliesToActivity):
        if activity in ctx.scoped_activities:
            return (
                f"directly scoped to the activity '{_label(ctx.g, activity)}' by an asserted graph fact "
                f"({ctx.scoped_activities[activity]}'s :Scopes statement), not an assumption"
            )
    return None


def _placeholder_reason(ctx: _TierContext, constraint: Node) -> str | None:
    """Placeholder equipment mapped onto a real component class via ``:genericEquivalentClass``."""
    for placeholder in ctx.g.objects(constraint, SG.appliesToEquipment):
        if set(ctx.g.objects(placeholder, SG.genericEquivalentClass)) & ctx.component_classes:
            return (
                f"applies to placeholder equipment '{_label(ctx.g, placeholder)}', which maps "
                f"onto this motor's own component class via :genericEquivalentClass -- "
                f"a real, checked match, not a broad-activity assumption"
            ) + _pending_note(ctx.g, placeholder)
    return None


def _regulatory_facts(g: rdflib.Graph, reasons: dict[Node, str]) -> list[Fact]:
    facts = []
    for constraint, reason in reasons.items():
        predicate = g.value(constraint, SG.hasPredicate)
        facts.append(Fact(
            section=f"Regulatory Requirement ({_label(g, predicate) if predicate else 'Requires'})",
            text=_text_or_placeholder(g.value(constraint, SG.constraintObjectDescription), "(no text recorded)")
            + _measure_level_text(g, constraint),
            source=_text_or_placeholder(g.value(constraint, SG.sourceClause), "(clause not recorded)"),
            included_because=reason,
        ))
    return facts


def _measure_level_text(g: rdflib.Graph, constraint: Node) -> str:
    """The ISO 45001 level of the measure a constraint requires, briefly, with its review status."""
    level = g.value(constraint, SG.requiresMeasureAtLevel)
    if level is None:
        return ""
    pending = " (unreviewed)" if _pending_note(g, constraint, level) else ""
    return f" [Measure: {_label(g, level).lower()}, level {g.value(level, SG.hierarchyRank)} of 5{pending}.]"


def _failure_risk_facts(g: rdflib.Graph, motor: Node, components: list[Node]) -> list[Fact]:
    """FMEA risks about this motor whose failure events occur in one of its components.

    A risk must name this motor via ``:appliesTo``. Without that check, a
    failure mode shared across manufacturers (the belt-tension merge) pulled
    the *other* manufacturer's risk, and its manual citation, into the answer.
    """
    facts = []
    for risk in g.subjects(RDF.type, SG.Risk):
        if (risk, SG.appliesTo, motor) not in g:
            continue
        cause = g.value(risk, SG.hasRiskSource)
        if cause is None:
            continue
        events = list(g.objects(cause, SG.givesRiseToEvent))
        if not any(o in components for event in events for o in g.objects(event, SG.occursIn)):
            continue
        treated_by = g.value(risk, SG.isTreatedBy)
        if treated_by:
            treated_note = f" Mitigated by: {_label(g, treated_by)}."
        else:
            treated_note = " No mitigation recorded in this pilot."
        cause_text = g.value(cause, SG.description) or _label(g, cause)
        withheld = WITHHELD_NOTE if (risk, SG.levelOfRiskStatus, SG.WithheldJudgment) in g else ""
        merged = MERGE_NOTE if any(_pending_note(g, event) for event in events) else ""
        facts.append(Fact(
            section=FMEA_SECTION,
            text=f"{cause_text} -> {str(_first_effect(g, events)).rstrip('.')}.{treated_note}{withheld}{merged}",
            source=_text_or_placeholder(g.value(cause, SG.sourceManual), "(source not recorded)"),
            included_because=FMEA_REASON,
        ))
    return facts


def _first_effect(g: rdflib.Graph, events: list[Node]) -> str | None:
    for event in events:
        effect = g.value(event, SG.hasConsequence)
        if effect is not None:
            return str(g.value(effect, SG.description) or _label(g, effect))
    return None


class GraphKnowledgeBase:
    """Object wrapper around a loaded graph, exposing retrieval as a method.

    Adapts the functional rdflib API above to the ``retrieve(query)`` shape the
    graph pipeline depends on, and caches the whole-corpus text used by the
    fabricated-authority check.

    Args:
        graph: A graph loaded with ``load_graph``.
    """

    def __init__(self, graph: rdflib.Graph) -> None:
        self.graph = graph
        self._corpus_text: str | None = None

    @classmethod
    def from_directory(cls, graph_dir: Path) -> GraphKnowledgeBase:
        """Loads the SafeGraph ``.ttl`` files under ``graph_dir``."""
        graph = load_graph(graph_dir)
        if len(graph) and not any(graph.subjects(RDF.type, SG.ModelingAssumption)):
            logger.warning(
                "The graph has no :ModelingAssumption nodes (ontology older than 0.3?): no constraint will be "
                "retrieved through the assumption or scoped-activity tiers."
            )
        return cls(graph)

    def retrieve(self, query: str) -> RetrievalResult:
        """Retrieves what the graph holds for ``query`` (see the module-level ``retrieve``)."""
        return retrieve(self.graph, query)

    def corpus_text(self) -> str:
        """Every citable string in the graph (computed once)."""
        if self._corpus_text is None:
            self._corpus_text = graph_corpus_text(self.graph)
        return self._corpus_text
