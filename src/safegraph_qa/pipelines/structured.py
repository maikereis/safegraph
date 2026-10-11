"""Citation by fact ID with structured (JSON-schema-constrained) output.

Free-text answers cite sources as strings the model types itself, so a
citation can be abbreviated ("[WEG IOM Manual §6.6 ALIGNMENT]" for
"WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT"), sub-referenced
("[NR-12 §12.11.3(b)]") or invented, and the checker can only string-match.
Here every retrieved item gets a short label (``F1``, ``F2``, ...), the model
must return JSON whose ``fact_ids`` are restricted by the schema to exactly
those labels, and the pipeline renders the labels back into the exact source
citations.

What this guarantees, and what it does not:

* Every citation points to a fact the model was actually shown -- by
  construction, so free-text ``citation_faithfulness_pct`` is ~100% and no
  longer informative for these pipelines.
* It does NOT guarantee the cited fact supports the claim. The evaluation
  metrics therefore score claims against *their own cited facts* (numbers
  per claim) and count claims that cite nothing.

Shared by the graph and vector-RAG pipelines so the ablation is symmetric.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from safegraph_qa.core.models import Evidence

STRUCTURED_SUFFIX = "-structured"

# (schema value, rendered heading), in answer order.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("direct_answer", "Answer"),
    ("safety_warning", "Critical safety warnings and hazards"),
    ("procedure_step", "Step-by-step instructions"),
    ("regulatory_requirement", "Applicable regulatory requirements"),
    ("failure_risk", "Known failure risks"),
    ("other", "Other relevant facts"),
)
_HEADINGS = dict(SECTIONS)

STRUCTURED_OUTPUT_RULES = """OUTPUT FORMAT -- replaces any instruction about square-bracket citations:
Every retrieved item below is labeled with an ID such as F1, F2, ... Answer ONLY with a JSON \
object of this shape:
{"claims": [{"section": ..., "fact_ids": ["F3", ...], "text": "..."}], "coverage_gaps": ["..."]}
- One claim per instruction, warning, requirement or risk. "text" states the claim in your own words.
- "fact_ids" lists the IDs of the retrieved items that state this claim. Choose them BEFORE writing the \
text, and write only what those items say. Leave "fact_ids" empty only for a sentence no item supports, \
and prefer leaving such a sentence out.
- "section" is one of: direct_answer (the direct answer to a yes/no or factual question), \
safety_warning, procedure_step, regulatory_requirement, failure_risk, other.
- For a yes/no question (including "is it safe to ...?", "can I skip ...?"), the FIRST claim must be a \
direct_answer that answers it, backed by the items stating the governing requirement.
- Put anything the retrieved items do not cover in "coverage_gaps", never in a claim: a sentence saying that \
something is not covered is a gap, not a claim.
- Do not put source names or brackets inside "text"; citations come from "fact_ids"."""


def fact_label(index: int) -> str:
    """The short ID shown to the model for the ``index``-th retrieved item (0-based)."""
    return f"F{index + 1}"


def label_evidence(evidence: Sequence[Evidence]) -> tuple[Evidence, ...]:
    """Adds a ``fact_id`` label to each evidence item's metadata, in order."""
    return tuple(
        Evidence(e.citation, e.text, e.score, {**e.metadata, "fact_id": fact_label(i)}) for i, e in enumerate(evidence)
    )


def answer_schema(fact_ids: Sequence[str]) -> dict[str, Any]:
    """JSON schema for the answer; ``fact_ids`` are restricted to the shown labels.

    ``fact_ids`` precedes ``text`` so constrained decoding picks the sources
    before generating the claim.
    """
    return {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "section": {"type": "string", "enum": [value for value, _ in SECTIONS]},
                        "fact_ids": {"type": "array", "items": {"type": "string", "enum": list(fact_ids)}},
                        "text": {"type": "string"},
                    },
                    "required": ["section", "fact_ids", "text"],
                },
            },
            "coverage_gaps": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["claims", "coverage_gaps"],
    }


@dataclass(frozen=True)
class Claim:
    """One claim of a structured answer."""

    section: str
    text: str
    fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class StructuredAnswer:
    """A parsed structured answer.

    Attributes:
        claims: Claims in the order the model produced them.
        coverage_gaps: Gaps the model reported.
        valid: Whether the output parsed and matched the expected shape.
        error: Why it did not, when ``valid`` is false.
        invalid_fact_ids: IDs the model used that were not shown to it
            (only possible if the backend did not enforce the schema).
    """

    claims: tuple[Claim, ...] = ()
    coverage_gaps: tuple[str, ...] = ()
    valid: bool = True
    error: str | None = None
    invalid_fact_ids: tuple[str, ...] = field(default_factory=tuple)


def parse_answer(raw: str, shown_ids: Sequence[str]) -> StructuredAnswer:
    """Parses and validates the model's JSON; never raises."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return StructuredAnswer(valid=False, error=f"not valid JSON: {exc}")
    if not isinstance(data, Mapping) or not isinstance(data.get("claims"), list):
        return StructuredAnswer(valid=False, error="missing 'claims' array")

    shown = set(shown_ids)
    claims, invalid = [], []
    for item in data["claims"]:
        if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
            return StructuredAnswer(valid=False, error="a claim lacks a 'text' string")
        ids = [str(i) for i in item.get("fact_ids") or [] if isinstance(i, str | int)]
        invalid += [i for i in ids if i not in shown]
        section = item.get("section") if item.get("section") in _HEADINGS else "other"
        claims.append(Claim(str(section), item["text"].strip(), tuple(i for i in ids if i in shown)))
    gaps = tuple(str(g).strip() for g in data.get("coverage_gaps") or [] if str(g).strip())
    return StructuredAnswer(tuple(claims), gaps, invalid_fact_ids=tuple(invalid))


def render_answer(answer: StructuredAnswer, citation_by_id: Mapping[str, str]) -> str:
    """Renders claims as Markdown, each followed by its exact source citations in brackets.

    Each citation gets its own brackets, so the free-text citation checker
    reads them one by one. Coverage gaps are rendered without brackets.
    """
    lines: list[str] = []
    for section, heading in SECTIONS:
        claims = [c for c in answer.claims if c.section == section]
        if not claims:
            continue
        lines += ["", f"**{heading}**"]
        for claim in claims:
            cites = "".join(f" [{citation_by_id[i]}]" for i in dict.fromkeys(claim.fact_ids))
            lines.append(f"- {claim.text}{cites}")
    if answer.coverage_gaps:
        lines += ["", "**Coverage gaps**"] + [f"- {gap}" for gap in answer.coverage_gaps]
    return "\n".join(lines).strip()


def structured_metadata(answer: StructuredAnswer, raw: str) -> dict[str, Any]:
    """What the evaluation layer needs to score claims against their own cited facts."""
    return {
        "valid": answer.valid,
        "error": answer.error,
        "claims": [{"section": c.section, "text": c.text, "fact_ids": list(c.fact_ids)} for c in answer.claims],
        "coverage_gaps": list(answer.coverage_gaps),
        "invalid_fact_ids": list(answer.invalid_fact_ids),
        "raw": raw,
    }


def generate(
    chat_model: object, messages: Sequence[Any], evidence: Sequence[Evidence]
) -> tuple[str, dict[str, Any] | None]:
    """Asks the model for a schema-constrained answer citing ``evidence`` by label.

    Args:
        chat_model: Must implement ``StructuredChatModel``.
        messages: Prompt whose evidence is labeled with ``fact_label``.
        evidence: The labeled evidence, in label order.

    Returns:
        ``(rendered_answer, structured_metadata)``. A dry run (empty model
        output) returns ``("", None)``.

    Raises:
        TypeError: If the model cannot produce schema-constrained output.
    """
    from safegraph_qa.core.ports import StructuredChatModel

    if not isinstance(chat_model, StructuredChatModel):
        raise TypeError(f"{type(chat_model).__name__} does not support structured (JSON-schema) output")
    ids = [fact_label(i) for i in range(len(evidence))]
    raw = chat_model.complete_json(messages, answer_schema(ids))
    if not raw:
        return "", None
    parsed = parse_answer(raw, ids)
    citations = {fact_label(i): e.citation for i, e in enumerate(evidence)}
    rendered = render_answer(parsed, citations) if parsed.valid else raw
    return rendered, structured_metadata(parsed, raw)
