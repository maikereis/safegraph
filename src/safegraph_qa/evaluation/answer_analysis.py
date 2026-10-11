"""Deterministic answer-text analysis, ported from ``check_answer_faithfulness_v2``.

Pure functions over strings, independent of any pipeline. They raise red
flags; they do not prove an answer safe, which still requires domain-expert
review.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

BRACKET_CITATION_RE = re.compile(r"\[([^\]]+)\]")
# Bracketed notes the models write that are not citations; counting them as
# unmatched citations dropped faithfulness to 0% on correct abstentions.
NON_CITATION_PREFIXES = ("coverage gap", "gap:", "note", "assumption", "uncited")
PAREN_CITATION_RE = re.compile(r"\(([^)]*(?:§|NR-\d|NFPA|IEC|ISO|IEEE|OSHA|UL\b)[^)]*)\)")
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
NUMERIC_CLAIM_RE = re.compile(
    rf"[±]?(?:{_NUMBER})(?:\s*[-–]\s*(?:{_NUMBER}))?\s*"
    r"(?:mm|Nm|N·m|%|°|º|degrees?|hours?|h\b|kg\b|g\b)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(_NUMBER)
# NR-12, NR 12, NR12, NR-06: Brazilian regulatory standards, checked like other authorities.
NR_TOKEN_RE = re.compile(r"\bNR[-\s]?(\d{1,2})\b")
# Case-sensitive on purpose: standards bodies are written in capitals, and a
# case-insensitive match flagged ordinary words ("ultimately" -> UL, "isolated" -> ISO).
AUTHORITY_TOKEN_RE = re.compile(r"\b(?:NFPA|IEC|IEEE|UL|OSHA|ISO)\b(?:\s*[\dA-Z][\dA-Za-z.\-]*)?")
_FRAME_SIZE_RE = re.compile(r"^IEC\s*(\d{2,3})$")

STATUS_CITED = "cited"
STATUS_UNCITED_DESPITE_EVIDENCE = "UNCITED_DESPITE_AVAILABLE_FACTS -- rule 2 violation, content unverifiable"
STATUS_NO_CITATIONS_EXPECTED = "no_citations_expected -- no facts were retrieved for this query"


@dataclass(frozen=True)
class CitationCheck:
    """Which citations in an answer match the evidence the model was shown.

    Attributes:
        bracket: Citations written as ``[...]`` (the required format).
        parenthetical: Citation-like ``(...)`` groups (a common model deviation).
        matched: Citations that match some evidence citation.
        unmatched: Citations matching no evidence: ungrounded.
    """

    bracket: tuple[str, ...]
    parenthetical: tuple[str, ...]
    matched: tuple[str, ...]
    unmatched: tuple[str, ...]
    ignored: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        """Number of citations checked."""
        return len(self.bracket) + len(self.parenthetical)

    @property
    def faithfulness_pct(self) -> float | None:
        """Share of citations that matched, or ``None`` when nothing was cited."""
        return round(100 * len(self.matched) / self.total, 1) if self.total else None


def check_citations(answer: str, valid_citations: Sequence[str]) -> CitationCheck:
    """Matches bracket and parenthetical citations against valid ones.

    A citation matches when it is a substring of a valid citation or vice
    versa, as in the original v2 checker. This tolerates e.g. citing one of
    two sections in "WEG IOM Manual §6.5 LEVELING, §6.6 ALIGNMENT".
    Bracketed notes such as ``[Coverage gap: ...]`` are set aside in
    ``ignored`` rather than counted as unmatched citations.
    """
    groups = BRACKET_CITATION_RE.findall(answer)
    ignored = tuple(g for g in groups if g.strip().lower().startswith(NON_CITATION_PREFIXES))
    bracket = tuple(g for g in groups if g not in ignored)
    parenthetical = tuple(PAREN_CITATION_RE.findall(answer))
    matched: list[str] = []
    unmatched: list[str] = []
    for citation in bracket + parenthetical:
        is_match = any(citation in valid or valid in citation for valid in valid_citations)
        (matched if is_match else unmatched).append(citation)
    return CitationCheck(bracket, parenthetical, tuple(matched), tuple(unmatched), ignored)


def fabricated_authorities(answer: str, reference_text: str) -> list[str]:
    """Standards, bodies and NR regulations named in the answer that appear nowhere in ``reference_text``.

    NR numbers are compared by value, so "NR 12", "NR12" and "NR-12" all
    match an "NR-12" source; "NR-35" in an answer is flagged when no source
    mentions NR-35.
    """
    cited = {match.strip() for match in AUTHORITY_TOKEN_RE.findall(answer)}
    reference_upper = reference_text.upper()
    fabricated = {a for a in cited if a.upper() not in reference_upper and not _is_known_frame_size(a, reference_upper)}
    known_nr = {int(n) for n in NR_TOKEN_RE.findall(reference_upper)}
    fabricated |= {f"NR-{int(n):02d}" for n in NR_TOKEN_RE.findall(answer.upper()) if int(n) not in known_nr}
    return sorted(fabricated)


def _is_known_frame_size(token: str, reference_upper: str) -> bool:
    """``IEC 132`` written for a motor frame size the sources mention as ``IEC frame 132``.

    Frame sizes are not standards; counting them as fabricated authorities
    inflated graph-rag's score whenever it named the pilot motor's frame.
    """
    match = _FRAME_SIZE_RE.match(token)
    return match is not None and f"FRAME {match.group(1)}" in reference_upper


def unfounded_numbers(answer: str, evidence_text: str) -> list[str]:
    """Number+unit claims in the answer whose numbers never appear in the evidence text.

    Compared by numeric value, not by string: "70°C" matches "70 °C",
    "25,000 hours" matches "25000 h", "0.10 mm" matches "0.1 mm". The unit
    is used only to decide what counts as a numeric *claim*; a value that
    appears in the evidence with a different unit still counts as found,
    a deliberately lenient choice that avoids false alarms on unit spelling.
    A range is unfounded if either end is.
    """
    known = _numbers(evidence_text)
    claims = {match.strip() for match in NUMERIC_CLAIM_RE.findall(answer)}
    return sorted(c for c in claims if not _numbers(c) <= known)


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in _NUMBER_RE.findall(text)}


def citation_status(citations_found: int, evidence_available: bool) -> str:
    """Distinguishes "cited", "uncited although evidence existed", and "nothing to cite".

    Uncited-despite-evidence is the worst case: claims cannot be verified, so
    it must not be mistaken for a clean answer.
    """
    if citations_found:
        return STATUS_CITED
    return STATUS_UNCITED_DESPITE_EVIDENCE if evidence_available else STATUS_NO_CITATIONS_EXPECTED
