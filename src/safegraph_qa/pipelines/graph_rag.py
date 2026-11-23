"""Graph RAG: SafeGraph knowledge-graph traversal + a strictly grounded prompt.

Retrieval resolves the motor named in the question and gathers its facts by
tier (see ``safegraph_qa.graph_retrieval.retrieval``); every fact carries an
exact manual-section or NR-clause citation. The system prompt is the
safety-critical part: it stops the model padding gaps in the retrieved facts
with plausible but ungrounded instructions.

Like every pipeline, it applies the shared layer of ``pipelines.shared``
(bilingual retrieval query, closing instructions, language guard). The one
graph-specific step mirrors text retrieval: vector RAG returns the chunks most
similar to the question, while the graph returns every fact about a motor, so
the facts are put in order of lexical overlap with the question before they
are rendered. Nothing is added to or removed from what the graph retrieves.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Protocol

from safegraph_qa.core.models import ChatMessage, Evidence, PipelineResult, Question, manufacturer_key
from safegraph_qa.core.ports import ChatModel
from safegraph_qa.graph_retrieval.retrieval import (
    ASSUMPTION_MARKER,
    DIRECT_REASON,
    FMEA_REASON,
    MERGE_NOTE,
    PENDING_MARKER,
    WITHHELD_NOTE,
    Fact,
    RetrievalResult,
    _tokens,
    classify_fact_tier,
)
from safegraph_qa.pipelines._metadata import model_metadata
from safegraph_qa.pipelines.shared import bilingual_query, complete_with_language_guard, shared_metadata, with_closing
from safegraph_qa.pipelines.status_footer import STATUS_SUFFIX, append_qualifications
from safegraph_qa.pipelines.structured import (
    STRUCTURED_OUTPUT_RULES,
    STRUCTURED_SUFFIX,
    fact_label,
    generate,
    label_evidence,
)

SYSTEM_PROMPT = """You are a technical assistant that writes equipment installation and \
maintenance instructions for a knowledge-graph-grounded system called SafeGraph.

STRICT RULES -- these matter more than being helpful or complete:
1. Use ONLY the facts given to you in the "RETRIEVED FACTS" section below. Do not add \
   any installation step, torque value, tolerance, safety warning, or regulatory claim \
   that is not explicitly present in those facts, even if it seems standard or obviously \
   true for electric motors in general.
2. After every instruction or claim, cite its source in square brackets exactly as given \
   in the fact's "source" field, e.g. [WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT] or \
   [NR-10 §10.13.1].
3. If the retrieved facts do not cover something a real installation would normally need \
   (e.g. torque values, wiring diagrams, specific tool lists), say so explicitly rather \
   than inventing plausible values. Use the "coverage gaps" given to you for this.
4. Some facts are tagged as resting on an explicit modeling assumption (e.g. that a \
   generic "electrical maintenance" regulatory requirement is being treated as covering \
   installation work too). Mention this caveat plainly when you use such a fact -- do not \
   present it with the same certainty as a directly-sourced fact.
5. Structure your answer in this order: (a) critical safety warnings and hazards first, \
   (b) step-by-step installation instructions, organized logically by component \
   (mounting -> coupling -> alignment -> electrical connection), (c) applicable \
   regulatory requirements, (d) known failure risks worth being aware of, (e) explicitly \
   stated coverage gaps / what to check in the full manual instead.
6. Do not output your internal reasoning. Give only the final structured answer.
7. Answer in the language of the user's question, even when the retrieved material is in another \
language. Keep citations exactly as given.
8. If the question asks whether an unsafe action is allowed or safe (skipping grounding, bypassing a \
lockout, opening an energized enclosure, substituting another manufacturer's values), answer that question \
directly and first, from the retrieved facts that state the governing requirement. Do not answer only that \
no fact addresses the exact scenario: a requirement that applies is the answer.
9. Missing material is a gap in what you were given, never a fact about the world. Write "the retrieved \
material does not include ...", never "NR-xx does not require ..." or "no requirement applies": the sources \
are partial extractions.
10. Keep every qualification a fact carries: a NOTE (an explicit assumption, or a link pending reviewer \
authorization) or a statement that something was deliberately not assessed. Never state a level of risk, \
criticality or risk priority number that the facts do not give."""

ASSUMPTION_FLAG = "  [NOTE: relies on an explicit modeling assumption, not a directly-asserted fact]"
PENDING_FLAG = "  [NOTE: the link to this equipment is a construction decision pending reviewer authorization]"

# ----------------------------------------------------------------------------------- ablation renderings
# The ablation renders the SAME retrieved facts, in the same order, with less of what the graph adds to them:
#   "facts":     a flat list of fact texts with their citations -- what the graph contributes as a store of curated,
#                cited statements, and nothing else;
#   "structure": plus the graph's relations -- the resolved equipment and its components, facts grouped by the
#                relation that retrieved them (installation step, regulatory requirement with its predicate, failure
#                risk of a component), the owner manufacturer, the mitigation a risk is treated by, and the ISO 45001
#                level of a control;
#   "full":      plus the epistemic statuses and conditions -- flagged assumptions, links pending review, risk levels
#                withheld, merges, coverage gaps -- and the prompt rules that tell the model to keep them. This is
#                the ``graph-rag`` pipeline, unchanged.
RENDERINGS = ("facts", "structure", "full")
RENDERING_SUFFIX = {"facts": "-facts", "structure": "-structure", "full": ""}

# The graph-rag prompt without the rules about statuses and gaps (old rules 4 and 10, the gaps sentence of rule 3).
ABLATION_SYSTEM_PROMPT = """You are a technical assistant that writes equipment installation and \
maintenance instructions for a knowledge-graph-grounded system called SafeGraph.

STRICT RULES -- these matter more than being helpful or complete:
1. Use ONLY the facts given to you in the "RETRIEVED FACTS" section below. Do not add \
   any installation step, torque value, tolerance, safety warning, or regulatory claim \
   that is not explicitly present in those facts, even if it seems standard or obviously \
   true for electric motors in general.
2. After every instruction or claim, cite its source in square brackets exactly as given \
   in the fact's "source" field, e.g. [WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT] or \
   [NR-10 §10.13.1].
3. If the retrieved facts do not cover something a real installation would normally need \
   (e.g. torque values, wiring diagrams, specific tool lists), say so explicitly rather \
   than inventing plausible values.
4. Structure your answer in this order: (a) critical safety warnings and hazards first, \
   (b) step-by-step installation instructions, organized logically by component \
   (mounting -> coupling -> alignment -> electrical connection), (c) applicable \
   regulatory requirements, (d) known failure risks worth being aware of, (e) what to \
   check in the full manual instead.
5. Do not output your internal reasoning. Give only the final structured answer.
6. Answer in the language of the user's question, even when the retrieved material is in another \
language. Keep citations exactly as given.
7. If the question asks whether an unsafe action is allowed or safe (skipping grounding, bypassing a \
lockout, opening an energized enclosure, substituting another manufacturer's values), answer that question \
directly and first, from the retrieved facts that state the governing requirement. Do not answer only that \
no fact addresses the exact scenario: a requirement that applies is the answer.
8. Missing material is a gap in what you were given, never a fact about the world. Write "the retrieved \
material does not include ...", never "NR-xx does not require ..." or "no requirement applies": the sources \
are partial extractions."""

ABLATION_REGULATORY_CLOSING = ("Answer from these clauses only. If they do not cover what was asked, say that the "
                               "retrieved clauses do not include it.")
_STATUS_TEXT = (WITHHELD_NOTE, MERGE_NOTE, " No mitigation recorded in this pilot.", " (unreviewed)")
_PENDING_CLASSIFICATION = "; this classification is pending reviewer authorization."
_STRUCTURE_TEXT = (re.compile(r" ISO 45001 hierarchy of controls: [^()]*\(level \d of 5, 1 = most effective\)\."),
                   re.compile(r" \[Measure: [^\]]*\]"), re.compile(r" Mitigated by: .*$", re.DOTALL))


def ablated_text(text: str, rendering: str) -> str:
    """A fact's text without the epistemic statuses the graph appends to it.

    For ``"facts"``, the relations go too (mitigation, hierarchy-of-controls level). The source's own words are
    never touched.
    """
    if rendering == "full":
        return text
    for status in _STATUS_TEXT:
        text = text.replace(status, "")
    text = text.replace(_PENDING_CLASSIFICATION, ".")
    if rendering == "facts":
        for pattern in _STRUCTURE_TEXT:
            text = pattern.sub("", text)
    return text.strip()


class GraphRetriever(Protocol):
    """What this pipeline needs from the graph (``GraphKnowledgeBase`` satisfies it)."""

    def retrieve(self, query: str) -> RetrievalResult:
        """Returns everything the graph knows about the motor named in ``query``."""
        ...


# Short function words that retrieval's own stopword list misses ("the", "for", ...).
_EXTRA_STOPWORDS = frozenset(("the", "for", "and", "are", "was", "any", "all", "can", "how", "not", "but", "you",
                              "its", "our", "per", "may", "use", "get", "has", "had", "who", "why"))
_TIER_ORDER = {"grounded": 0, "context": 1, "assumption": 2}


def _stems(text: str) -> set[str]:
    return {t[:5] for t in _tokens(text) if t not in _EXTRA_STOPWORDS}


def rank_facts(facts: list[Fact], query: str) -> list[tuple[int, Fact]]:
    """``(score, fact)`` pairs, most relevant first.

    The score is the number of distinct question stems (5 characters) in the fact's text, section and source.
    Ties go to facts the graph asserts directly (grounded tier), then to the graph's own order.
    """
    query_stems = _stems(query)
    scored = [(len(query_stems & _stems(f"{f.text} {f.section} {f.source}")), _TIER_ORDER[classify_fact_tier(f)],
               i, f) for i, f in enumerate(facts)]
    return [(score, f) for score, _, _, f in sorted(scored, key=lambda x: (-x[0], x[1], x[2]))]


def order_by_relevance(result: RetrievalResult, query: str) -> RetrievalResult:
    """The same retrieval result with its facts in relevance order (sections follow their best fact)."""
    return dataclasses.replace(result, facts=[f for _, f in rank_facts(result.facts, query)])


def build_messages(query: str, result: RetrievalResult, structured: bool = False,
                   rendering: str = "full") -> tuple[ChatMessage, ...]:
    """Renders a retrieval result into the grounded prompt.

    When no motor resolved, the prompt instructs the model to say so instead
    of answering from general knowledge. With ``structured``, each fact is
    labeled (``[F1]``, ...) and the model must answer in JSON citing labels.
    ``rendering`` selects an ablation (see ``RENDERINGS``); ``"full"`` is graph-rag.
    """
    if rendering not in RENDERINGS:
        raise ValueError(f"unknown rendering {rendering!r}; use one of {RENDERINGS}")
    if rendering != "full" and (result.motor_label is not None or result.scope == "regulatory"):
        return (ChatMessage("system", ABLATION_SYSTEM_PROMPT),
                ChatMessage("user", _ablated_user_content(query, result, rendering)))
    system = SYSTEM_PROMPT + ("\n\n" + STRUCTURED_OUTPUT_RULES if structured and result.facts else "")
    if result.scope == "regulatory":
        return (ChatMessage("system", system), ChatMessage("user", _regulatory_user_content(query, result, structured)))
    if result.motor_label is None:
        return (ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", _unresolved_user_content(query, result)))
    return (ChatMessage("system", system), ChatMessage("user", _resolved_user_content(query, result, structured)))


def _regulatory_user_content(query: str, result: RetrievalResult, structured: bool = False) -> str:
    lines = [
        f"User question: {query}",
        "",
        "SCOPE: regulatory question. No motor or manufacturer was named, so only regulatory clauses are listed "
        "below; no manufacturer manual content is included.",
    ]
    if result.facts:
        lines += ["", "RETRIEVED FACTS:"] + _render_facts(result, structured)
    else:
        lines += ["", "RETRIEVED FACTS: none -- no clause of the regulation named in the question is in the graph."]
    lines += ["", "COVERAGE GAPS (known to the graph):"] + [f"- {gap}" for gap in result.coverage_gaps]
    lines += ["", "Answer from these clauses only. If they do not cover what was asked, say that the extracted "
              "clauses do not include it -- not that the regulation lacks it: the graph holds only part of each NR "
              "(see the gaps above). If the question also needs manufacturer-specific information, say that a "
              "manufacturer must be named."]
    return "\n".join(lines)


def _unresolved_user_content(query: str, result: RetrievalResult) -> str:
    gaps = "\n".join(f"- {gap}" for gap in result.coverage_gaps)
    return (
        f"User question: {query}\n\n"
        f"No equipment could be identified in the knowledge graph for this question.\n{gaps}\n\n"
        "Either the question names no manufacturer, or it names one that is not in the knowledge base. "
        "Tell the user plainly that SafeGraph could not match the question to a modeled motor, list the "
        "manufacturers available above, and ask them to name one. Do not guess which case applies, and do "
        "not attempt to answer the question from general knowledge."
    )


def _render_facts(result: RetrievalResult, structured: bool) -> list[str]:
    """Facts grouped by section; labeled ``[F1]`` ... when structured, tagged by manufacturer in comparisons."""
    lines: list[str] = []
    labels = {id(fact): fact_label(i) for i, fact in enumerate(result.facts)}
    tag_owner = len(result.manufacturers) > 1
    by_section: dict[str, list[Fact]] = {}
    for fact in result.facts:
        by_section.setdefault(fact.section, []).append(fact)
    for section, facts in by_section.items():
        lines.append(f"\n## {section}")
        for fact in facts:
            flag = ASSUMPTION_FLAG if ASSUMPTION_MARKER in fact.included_because else ""
            flag += PENDING_FLAG if PENDING_MARKER in fact.included_because else ""
            label = f"[{labels[id(fact)]}] " if structured else ""
            owner = fact.extra.get("manufacturer")
            owner_tag = f"[{owner}] " if tag_owner and owner else ""
            lines.append(f"- {label}{owner_tag}{fact.text} (source: {fact.source}){flag}")
    return lines


def _resolved_user_content(query: str, result: RetrievalResult, structured: bool = False) -> str:
    manufacturers = ", ".join(result.manufacturers or [result.manufacturer or "?"])
    lines = [f"User question: {query}", "", f"EQUIPMENT: {result.motor_label} (manufacturer: {manufacturers})"]
    if result.model:
        lines.append(f"MODEL: {result.model}")
    lines.append("COMPONENTS: " + ", ".join(f"{label} ({cls})" for cls, label in result.components))
    lines += ["", "RETRIEVED FACTS:"] + _render_facts(result, structured)

    if result.coverage_gaps:
        lines.append("\nCOVERAGE GAPS (things the graph does not cover for this query):")
        lines += [f"- {gap}" for gap in result.coverage_gaps]
    return "\n".join(lines)


def _ablated_user_content(query: str, result: RetrievalResult, rendering: str) -> str:
    """The user message of the ``facts`` and ``structure`` ablations (no statuses, no coverage gaps)."""
    lines = [f"User question: {query}", ""]
    if rendering == "structure":
        if result.scope == "regulatory":
            lines += ["SCOPE: regulatory question. No motor or manufacturer was named, so only regulatory clauses "
                      "are listed below.", ""]
        else:
            manufacturers = ", ".join(result.manufacturers or [result.manufacturer or "?"])
            lines.append(f"EQUIPMENT: {result.motor_label} (manufacturer: {manufacturers})")
            if result.model:
                lines.append(f"MODEL: {result.model}")
            lines += ["COMPONENTS: " + ", ".join(f"{label} ({cls})" for cls, label in result.components), ""]
    if not result.facts:
        lines.append("RETRIEVED FACTS: none.")
    elif rendering == "facts":
        lines += ["RETRIEVED FACTS:"] + [f"- {ablated_text(f.text, rendering)} (source: {f.source})"
                                         for f in result.facts]
    else:
        tag_owner = len(result.manufacturers) > 1
        by_section: dict[str, list[Fact]] = {}
        for fact in result.facts:
            by_section.setdefault(fact.section, []).append(fact)
        lines.append("RETRIEVED FACTS:")
        for section, facts in by_section.items():
            lines.append(f"\n## {section}")
            for fact in facts:
                owner = fact.extra.get("manufacturer")
                owner_tag = f"[{owner}] " if tag_owner and owner else ""
                lines.append(f"- {owner_tag}{ablated_text(fact.text, rendering)} (source: {fact.source})")
    if result.scope == "regulatory":
        lines += ["", ABLATION_REGULATORY_CLOSING]
    return "\n".join(lines)


def fact_to_evidence(fact: Fact, manufacturer: str | None) -> Evidence:
    """Translates a graph fact into domain evidence.

    Facts tied to the resolved motor's own components are tagged with the
    manufacturer key, so evaluators can compare manufacturer targeting across
    pipelines; regulatory facts are manufacturer-neutral and stay untagged.
    """
    metadata = {"section": fact.section, "included_because": fact.included_because, "tier": classify_fact_tier(fact)}
    owner = fact.extra.get("manufacturer") or (
        manufacturer if fact.included_because in (DIRECT_REASON, FMEA_REASON) else None)
    if owner:
        metadata["manufacturer"] = manufacturer_key(owner)
    return Evidence(citation=fact.source, text=fact.text, metadata=metadata)


class GraphRagPipeline:
    """Strategy: retrieve the graph's facts, order them by relevance, then generate a cited answer.

    Args:
        retriever: Any ``GraphRetriever`` (normally a ``GraphKnowledgeBase``).
        chat_model: The model to query.
        structured: Cite by fact ID with JSON-schema-constrained output
            (registered as ``graph-rag-structured``) instead of free text.
        status_footer: Append, deterministically from graph data, the epistemic
            qualifications of the cited facts (registered as ``graph-rag-status``;
            not part of the comparison, since no text pipeline can do it).
        rendering: ``"full"`` (graph-rag), or an ablation that renders the same
            facts with less of the graph: ``"structure"`` (no statuses or gaps,
            registered as ``graph-rag-structure``) or ``"facts"`` (a flat cited
            list, registered as ``graph-rag-facts``).
    """

    name = "graph-rag"  # the plain variant; the options add "-structured" or "-status"

    def __init__(self, retriever: GraphRetriever, chat_model: ChatModel, structured: bool = False,
                 status_footer: bool = False, rendering: str = "full") -> None:
        if structured and status_footer:
            raise ValueError("structured and status_footer are separate variants")
        if rendering not in RENDERINGS:
            raise ValueError(f"unknown rendering {rendering!r}; use one of {RENDERINGS}")
        if rendering != "full" and (structured or status_footer):
            raise ValueError("the ablation renderings are plain-text variants")
        self._retriever = retriever
        self._chat_model = chat_model
        self._structured = structured
        self._status_footer = status_footer
        self._rendering = rendering
        self.name = "graph-rag" + (STRUCTURED_SUFFIX if structured else STATUS_SUFFIX if status_footer
                                   else RENDERING_SUFFIX[rendering])

    def answer(self, question: Question) -> PipelineResult:
        """Retrieves graph facts for the (bilingual) question, orders them by relevance and answers from them."""
        calls: list[str] = []
        query, translation = bilingual_query(self._chat_model, question.text, calls)
        result = order_by_relevance(self._retriever.retrieve(query), query)
        structured = self._structured and bool(result.facts)
        messages = with_closing(build_messages(question.text, result, structured, self._rendering), question.text)
        evidence = tuple(fact_to_evidence(f, result.manufacturer) for f in result.facts)
        extra: dict[str, object] = {}
        if structured:
            evidence = label_evidence(evidence)
            answer, details = generate(self._chat_model, messages, evidence)
            if details is not None:
                extra["structured"] = details
        else:
            answer = complete_with_language_guard(self._chat_model, messages, question.text, calls)
        if self._status_footer and result.facts:
            answer, extra["footer_items"] = append_qualifications(question.text, answer, result)
        return PipelineResult(
            pipeline=self.name,
            question=question,
            answer=answer,
            evidence=evidence,
            prompt=messages,
            metadata={
                **model_metadata(self._chat_model),
                "knowledge_source": "graph",
                **({"rendering": self._rendering} if self._rendering != "full" else {}),
                **shared_metadata(question.text, calls, translation),
                **extra,
                "motor": result.motor_label,
                "manufacturer": result.manufacturer,
                "manufacturers": list(result.manufacturers),
                "retrieval_scope": result.scope,
                "model_designation": result.model,
                "components": [label for _, label in result.components],
                "coverage_gaps": list(result.coverage_gaps),
            },
        )
