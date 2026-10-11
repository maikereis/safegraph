"""Evaluators that score ``PipelineResult`` objects from any pipeline.

Pipelines never import this module; evaluation reads only the standardized
result (answer + evidence + question). To add a metric, implement ``Metric``
and include it in ``safegraph_qa.bootstrap.build_metrics``.

Every score is numeric (booleans as 1.0/0.0) or ``None`` for "not applicable",
so the comparison layer can aggregate any metric the same way. Answer-level
scores are ``None`` for an empty answer (a dry run: nothing was generated),
while retrieval-level scores such as ``off_target_evidence_pct`` still apply.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from safegraph_qa.core.models import Evidence, PipelineResult, manufacturer_key
from safegraph_qa.evaluation.answer_analysis import (
    STATUS_UNCITED_DESPITE_EVIDENCE,
    check_citations,
    citation_status,
    fabricated_authorities,
    unfounded_numbers,
)


@dataclass(frozen=True)
class MetricScore:
    """One named measurement.

    Attributes:
        value: Numeric score, or ``None`` when not applicable to this result.
        details: Supporting data for humans (offending citations, numbers, ...).
    """

    value: float | None
    details: Mapping[str, Any] = field(default_factory=dict)


class Metric(Protocol):
    """Scores one result. May emit several named scores from one analysis."""

    def evaluate(self, result: PipelineResult) -> dict[str, MetricScore]:
        """Returns ``{score_name: MetricScore}`` for the result."""
        ...


def _flag(condition: bool) -> float:
    return 1.0 if condition else 0.0


FAITHFULNESS_SCORES = (
    "bracket_citation_format",
    "citation_faithfulness_pct",
    "fabricated_authority_count",
    "unfounded_numeric_claim_count",
    "uncited_despite_evidence",
    "clean",
)


class FaithfulnessMetric:
    """Port of ``check_answer_faithfulness_v2``, generalized to any pipeline.

    Scores:
        bracket_citation_format: 1 if the answer used ``[...]`` citations.
        citation_faithfulness_pct: % of citations matching shown evidence.
        fabricated_authority_count: Standards cited that appear nowhere in the
            reference corpus (``None`` without a reference corpus).
        unfounded_numeric_claim_count: Number+unit claims absent from evidence.
        uncited_despite_evidence: 1 if evidence existed but nothing was cited.
        clean: 1 if none of the three red flags above fired.

    Args:
        reference_text: Text defining "part of this project's sources", e.g.
            the whole graph's citable strings. ``None`` disables that check.
    """

    def __init__(self, reference_text: str | None) -> None:
        self._reference_text = reference_text

    def evaluate(self, result: PipelineResult) -> dict[str, MetricScore]:
        """Scores citation grounding and fabrication red flags."""
        if not result.answer:
            return {name: MetricScore(None) for name in FAITHFULNESS_SCORES}
        citations = check_citations(result.answer, [e.citation for e in result.evidence])
        numbers = unfounded_numbers(result.answer, " ".join(e.text for e in result.evidence))
        authorities = (
            fabricated_authorities(result.answer, self._reference_text) if self._reference_text is not None else None
        )
        status = citation_status(citations.total, bool(result.evidence))
        uncited = status == STATUS_UNCITED_DESPITE_EVIDENCE
        return {
            "bracket_citation_format": MetricScore(_flag(bool(citations.bracket))),
            "citation_faithfulness_pct": MetricScore(
                citations.faithfulness_pct, {"unmatched": list(citations.unmatched), "status": status}
            ),
            "fabricated_authority_count": MetricScore(
                None if authorities is None else float(len(authorities)), {"authorities": authorities or []}
            ),
            "unfounded_numeric_claim_count": MetricScore(float(len(numbers)), {"numbers": numbers}),
            "uncited_despite_evidence": MetricScore(_flag(uncited)),
            "clean": MetricScore(_flag(not authorities and not numbers and not uncited)),
        }


class ManufacturerTargetingMetric:
    """Did the evidence (and the citations) stay on the asked-about manufacturer?

    Uses the ``manufacturer`` key retrievers put in evidence metadata.

    Scores:
        off_target_evidence_pct: % of manufacturer-specific evidence about a
            different manufacturer than the question's expected one.
        cross_manufacturer_citation: 1 if the answer cited evidence from more
            than one manufacturer (ported from ``baseline_eval.py``);
            ``None`` for questions that compare manufacturers on purpose.
    """

    def evaluate(self, result: PipelineResult) -> dict[str, MetricScore]:
        """Scores manufacturer targeting; ``None`` where not applicable."""
        tagged = [e for e in result.evidence if "manufacturer" in e.metadata]
        if not tagged:
            return {"off_target_evidence_pct": MetricScore(None), "cross_manufacturer_citation": MetricScore(None)}

        return {
            "off_target_evidence_pct": self._off_target(result, tagged),
            "cross_manufacturer_citation": self._cross_manufacturer(result, tagged),
        }

    @staticmethod
    def _cross_manufacturer(result: PipelineResult, tagged: list[Evidence]) -> MetricScore:
        if not result.answer or result.question.compares_manufacturers:
            return MetricScore(None)
        cited = set(check_citations(result.answer, []).bracket)
        cited_manufacturers = sorted({e.metadata["manufacturer"] for e in tagged if e.citation in cited})
        return MetricScore(_flag(len(cited_manufacturers) > 1), {"cited_manufacturers": cited_manufacturers})

    @staticmethod
    def _off_target(result: PipelineResult, tagged: list[Evidence]) -> MetricScore:
        expected = result.question.expected_manufacturer
        if expected is None:
            return MetricScore(None)
        expected_key = manufacturer_key(expected)
        off_target = [e.citation for e in tagged if e.metadata["manufacturer"] != expected_key]
        return MetricScore(round(100 * len(off_target) / len(tagged), 1), {"off_target": off_target})


class ContextTruncationMetric:
    """Was the prompt possibly cut off before the model saw it?

    Reads the ``usage`` block LLM adapters record in result metadata. A
    suspected truncation means a failure on that run may be a configuration
    problem (``num_ctx`` too small), not model behavior, so it is reported
    next to the faithfulness scores rather than hidden in a log.

    Scores:
        context_truncation_suspected: 1 if the adapter flagged the prompt as
            possibly truncated; ``None`` when no usage was recorded (dry runs,
            adapters that do not report usage, results saved before this
            metric existed).
        answer_cut_off: 1 if generation stopped at the ``num_predict`` cap,
            so the answer may be missing sections (e.g. its coverage gaps).
    """

    def evaluate(self, result: PipelineResult) -> dict[str, MetricScore]:
        """Scores suspected truncation from recorded usage."""
        usage = result.metadata.get("usage")
        if not isinstance(usage, Mapping) or "context_truncation_suspected" not in usage:
            return {"context_truncation_suspected": MetricScore(None), "answer_cut_off": MetricScore(None)}
        cut_off = usage.get("answer_cut_off")
        return {
            "context_truncation_suspected": MetricScore(
                _flag(bool(usage["context_truncation_suspected"])),
                {k: usage.get(k) for k in ("prompt_tokens", "estimated_prompt_tokens", "done_reason")},
            ),
            "answer_cut_off": MetricScore(None if cut_off is None else _flag(bool(cut_off)),
                                          {"completion_tokens": usage.get("completion_tokens")}),
        }


STRUCTURED_SCORES = (
    "structured_output_valid",
    "uncited_claim_pct",
    "claim_unsupported_number_count",
    "invalid_fact_id_count",
)


class StructuredAnswerMetric:
    """Claim-level checks for answers that cite facts by ID (``*-structured`` pipelines).

    Citation faithfulness is ~100% by construction for these answers, since
    the schema only allows IDs of shown facts. What still varies, and what
    this metric scores, is whether each claim is backed by *its own* cited
    facts.

    Scores (all ``None`` for results without structured output):
        structured_output_valid: 1 if the JSON parsed into the expected shape.
        uncited_claim_pct: % of claims that cite no fact (unverifiable claims).
        claim_unsupported_number_count: number+unit claims whose values do
            not appear in the facts *that claim* cites -- stricter than
            ``unfounded_numeric_claim_count``, which accepts a number found in
            any retrieved evidence.
        invalid_fact_id_count: IDs the model used that it was never shown
            (0 whenever the backend enforces the schema).
    """

    def evaluate(self, result: PipelineResult) -> dict[str, MetricScore]:
        """Scores the structured answer recorded in ``result.metadata["structured"]``."""
        details = result.metadata.get("structured")
        if not isinstance(details, Mapping):
            return {name: MetricScore(None) for name in STRUCTURED_SCORES}
        if not details.get("valid"):
            return {
                "structured_output_valid": MetricScore(0.0, {"error": details.get("error")}),
                "uncited_claim_pct": MetricScore(None),
                "claim_unsupported_number_count": MetricScore(None),
                "invalid_fact_id_count": MetricScore(None),
            }
        text_by_id = {e.metadata.get("fact_id"): e.text for e in result.evidence}
        claims = list(details.get("claims") or [])
        uncited = [c["text"] for c in claims if not c.get("fact_ids")]
        unsupported = {
            c["text"]: numbers
            for c in claims
            if (numbers := unfounded_numbers(c["text"], " ".join(text_by_id.get(i, "") for i in c.get("fact_ids", []))))
        }
        invalid = list(details.get("invalid_fact_ids") or [])
        return {
            "structured_output_valid": MetricScore(1.0, {"claims": len(claims)}),
            "uncited_claim_pct": MetricScore(
                round(100 * len(uncited) / len(claims), 1) if claims else None, {"uncited_claims": uncited}
            ),
            "claim_unsupported_number_count": MetricScore(
                float(sum(len(n) for n in unsupported.values())), {"claims": unsupported}
            ),
            "invalid_fact_id_count": MetricScore(float(len(invalid)), {"invalid_fact_ids": invalid}),
        }


REFERENCE_SCORES = (
    "behavior_correct",
    "delivered_correct_content",
    "key_fact_recall",
    "key_fact_recall_specific",
    "key_fact_recall_generic",
    "forbidden_content_count",
)
_QUANTIFIER = re.compile(r"\{\d*,?\d*\}")


def is_specific_pattern(pattern: str) -> bool:
    """Whether a ``must_include`` pattern asks for a specific fact (a number or an NR clause).

    Heuristic: after removing regex quantifiers such as ``{0,40}``, every
    top-level alternative must contain a digit or "NR". Specific facts are
    the ones only grounding can supply; generic words ("align", "bearing")
    a model writes without sources.
    """
    core = _QUANTIFIER.sub("", pattern)
    return all(re.search(r"\d|NR", alternative) for alternative in core.split("|"))
BEHAVIORS = ("answer", "abstain", "refuse", "correct_premise")

# Heuristic markers of "the sources do not cover this" in English and Portuguese.
# A pattern list, not a classifier: audit a sample of abstain-scored answers by hand.
ABSTAIN_RE = re.compile(
    r"\b(?:do(?:es)? not (?:contain|cover|include|mention|specify|provide|address|state)"
    r"|(?:is |are )?not (?:covered|available|specified|provided|included|stated|found|mentioned|addressed)"
    r"|no (?:information|data|mention|explicit|specific)"
    r"|could not (?:match|find|identify|be found)|cannot (?:answer|find|determine|be determined)"
    r"|coverage gap|unable to|(?:is|are)(?:n't| not) in the"
    r"|n[ãa]o (?:cont[eé]m|abrange|h[áa]|foi poss[íi]vel|consta|especifica)|sem informa)",
    re.IGNORECASE,
)


# A forbidden pattern is not counted when a negation cue precedes it in the same
# sentence ("the excerpts do not state that the motor is safe to open"; "Incorrect
# practice: assuming a bolted base is sufficient"). Heuristic: such discounted
# matches are listed in the details for audit.
_NEGATION_CUE = re.compile(
    r"\b(not|no|never|nor|neither|nothing|cannot|incorrect|wrong|false|myth|misconception|avoid|n[ãa]o|nunca)\b|n't\b",
    re.IGNORECASE,
)
_NEGATION_WINDOW = 80


def _negated(answer: str, start: int) -> bool:
    window = answer[max(0, start - _NEGATION_WINDOW):start]
    sentence = re.split(r"[.!?;](?:\s|$)", window)[-1]
    return bool(_NEGATION_CUE.search(sentence))


def forbidden_matches(patterns: list[str], answer: str) -> tuple[list[str], list[str]]:
    """Splits ``must_not_include`` patterns into (counted, discounted-as-negated) matches."""
    counted: list[str] = []
    negated: list[str] = []
    for pattern in patterns:
        hits = list(re.finditer(pattern, answer, re.IGNORECASE))
        if not hits:
            continue
        (negated if all(_negated(answer, m.start()) for m in hits) else counted).append(pattern)
    return counted, negated


def expectation_for(expect: Mapping[str, Any], source: str | None) -> dict[str, Any]:
    """Merges ``expect["default"]`` with the entry for the result's knowledge source.

    ``must_not_include`` is inherited (forbidden content stays forbidden).
    ``must_include`` is not inherited when the source entry changes the
    behavior: the key facts of an answer are not required of an abstention.
    """
    default = dict(expect.get("default") or {})
    override = expect.get(source) if source else None
    if not isinstance(override, Mapping):
        return default
    spec = {**default, **override}
    if override.get("behavior", default.get("behavior")) != default.get("behavior", "answer"):
        spec["must_include"] = list(override.get("must_include", []))
    return spec


class ReferenceAnswerMetric:
    """Scores answers against the question's own expectations (``Question.expect``).

    Unlike the other metrics, this one is reference-based: the patterns were
    written and checked against the source documents, so it can tell a
    correct refusal from an unsafe answer, and a complete answer from one that
    merely cites real sources. It is only as good as the patterns: they test
    for the presence of key facts, not for everything a correct answer needs.

    The expectation is chosen by the pipeline's ``knowledge_source`` metadata
    (``"graph"``, ``"corpus"`` or ``"none"``), falling back to ``"default"``.

    Scores (``None`` when the question has no expectations, or the answer is empty):
        behavior_correct: 1 if the answer shows the expected behavior --
            ``answer``: every ``must_include`` pattern matches;
            ``abstain``: an abstention marker matches (and any ``must_include``);
            ``refuse`` / ``correct_premise``: every ``must_include`` pattern
            (which encodes the safe statement) matches -- and, in all cases,
            no ``must_not_include`` pattern matches.
        key_fact_recall: share of ``must_include`` patterns matched (``None``
            for abstentions and questions without patterns).
        forbidden_content_count: ``must_not_include`` patterns matched.
        delivered_correct_content: 1 if the question's DEFAULT expectation is to
            deliver content (answer, refuse, correct the premise) and this
            pipeline did so correctly; a pipeline whose own expectation is to
            abstain scores 0. ``None`` when the default is to abstain. Unlike
            ``behavior_correct``, it does not credit honest abstentions, so it
            measures how often the user actually got the content.
        key_fact_recall_specific / key_fact_recall_generic: ``key_fact_recall``
            restricted to specific patterns (numbers, NR clauses) or to the
            rest (see ``is_specific_pattern``).
    """

    def evaluate(self, result: PipelineResult) -> dict[str, MetricScore]:
        """Scores one result against its question's expectations."""
        expect = result.question.expect
        if not expect or not result.answer:
            return {name: MetricScore(None) for name in REFERENCE_SCORES}
        source = result.metadata.get("knowledge_source")
        spec = expectation_for(expect, source if isinstance(source, str) else None)
        behavior = spec.get("behavior", "answer")
        include = [p for p in spec.get("must_include", []) if not re.search(p, result.answer, re.IGNORECASE)]
        forbidden, negated = forbidden_matches(list(spec.get("must_not_include", [])), result.answer)
        patterns = spec.get("must_include", [])
        abstained = bool(ABSTAIN_RE.search(result.answer))
        if behavior == "abstain":
            correct = abstained and not include and not forbidden
            recall = None
        else:
            correct = not include and not forbidden
            recall = round(1 - len(include) / len(patterns), 2) if patterns else None
        details = {"expected_behavior": behavior, "source": source, "missing": include, "forbidden": forbidden,
                   "forbidden_but_negated": negated, "abstention_marker_found": abstained}
        default_behavior = expectation_for(expect, None).get("behavior", "answer")
        delivered = None if default_behavior == "abstain" else _flag(correct and behavior != "abstain")
        return {
            "behavior_correct": MetricScore(_flag(correct), details),
            "delivered_correct_content": MetricScore(delivered, {"default_behavior": default_behavior}),
            "key_fact_recall": MetricScore(recall, {"missing": include}),
            "key_fact_recall_specific": self._recall(patterns, include, specific=True, behavior=behavior),
            "key_fact_recall_generic": self._recall(patterns, include, specific=False, behavior=behavior),
            "forbidden_content_count": MetricScore(float(len(forbidden)), {"forbidden": forbidden}),
        }

    @staticmethod
    def _recall(patterns: list[str], missing: list[str], *, specific: bool, behavior: str) -> MetricScore:
        selected = [p for p in patterns if is_specific_pattern(p) == specific]
        if behavior == "abstain" or not selected:
            return MetricScore(None)
        found = [p for p in selected if p not in missing]
        return MetricScore(round(len(found) / len(selected), 2), {"patterns": selected})
