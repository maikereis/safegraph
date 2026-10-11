"""The ``graph-rag-status`` footer: epistemic qualifications appended from graph data, not by the model.

For the facts an answer cites (and, for questions about a level of risk, the FMEA facts), the footer states
the qualifications the graph records: a flagged modeling assumption, a link or merge that is a construction
decision not yet reviewed, a level of risk deliberately withheld. The text is fixed; nothing is generated.
This is not part of the pipeline comparison: no text pipeline can do it.
"""

from __future__ import annotations

import re

from safegraph_qa.evaluation.answer_analysis import check_citations
from safegraph_qa.graph_retrieval.retrieval import (
    ASSUMPTION_MARKER,
    FMEA_SECTION,
    MERGE_NOTE,
    PENDING_MARKER,
    WITHHELD_NOTE,
    Fact,
    RetrievalResult,
)
from safegraph_qa.pipelines.shared import detect_language

STATUS_SUFFIX = "-status"

_QUAL_TEXT = {
    "assumption": {"en": "rests on a flagged modeling assumption ({detail}); no source states it",
                   "pt": "depende de uma suposição de modelagem sinalizada ({detail}); nenhuma fonte a afirma"},
    "pending": {"en": "its link to this equipment is a construction decision not yet reviewed",
                "pt": "sua ligação a este equipamento é uma decisão de construção ainda não revisada"},
    "withheld": {"en": "level of risk not assessed: deliberately withheld until a safety engineer assesses it",
                 "pt": "nível de risco não avaliado: deliberadamente omitido até avaliação por um engenheiro de "
                       "segurança"},
    "merge": {"en": "treating the WEG and ABB warnings as one failure mode is a construction decision not yet "
                    "reviewed",
              "pt": "tratar os alertas da WEG e da ABB como um único modo de falha é uma decisão de construção "
                    "ainda não revisada"},
}
FOOTER_HEADER = {
    "en": "Qualifications recorded in the SafeGraph knowledge graph (added automatically):",
    "pt": "Ressalvas registradas no grafo de conhecimento SafeGraph (adicionadas automaticamente):",
}
RISK_LEVEL_QUESTION_RE = re.compile(
    r"\b(level of risk|risk level|criticality|how critical|critical is|RPN|risk priority|nível de risco|"
    r"criticidade|severity)\b", re.IGNORECASE)
_ACTIVITY_RE = re.compile(r"generic activity '([^']+)'")


def fact_qualifications(fact: Fact) -> list[str]:
    """The status keys a fact carries, from graph-derived markers in its text and reason."""
    keys = []
    if ASSUMPTION_MARKER in fact.included_because:
        keys.append("assumption")
    if PENDING_MARKER in fact.included_because:
        keys.append("pending")
    if WITHHELD_NOTE.strip() in fact.text:
        keys.append("withheld")
    if MERGE_NOTE.strip()[:60] in fact.text:
        keys.append("merge")
    return keys


def qualification_footer(facts: list[Fact], language: str) -> tuple[str, int]:
    """A footer grouping the given facts' qualifications; ``("", 0)`` when there are none."""
    grouped: dict[str, list[str]] = {}
    details: dict[str, str] = {}
    for fact in facts:
        for key in fact_qualifications(fact):
            sources = grouped.setdefault(key, [])
            if fact.source not in sources:
                sources.append(fact.source)
            if key == "assumption" and (m := _ACTIVITY_RE.search(fact.included_because)):
                details.setdefault(key, m.group(1))
    if not grouped:
        return "", 0
    lines = ["", "---", FOOTER_HEADER[language]]
    for key, sources in grouped.items():
        text = _QUAL_TEXT[key][language].format(detail=details.get(key, "see the fact's note"))
        lines.append(f"- {text}: " + ", ".join(f"[{s}]" for s in sources[:6])
                     + (f" (+{len(sources) - 6})" if len(sources) > 6 else ""))
    return "\n".join(lines), len(grouped)


def append_qualifications(question: str, answer: str, result: RetrievalResult) -> tuple[str, int]:
    """Appends the qualifications of the cited facts (and, for risk-level questions, of the FMEA facts)."""
    cited = set(check_citations(answer, [f.source for f in result.facts]).matched)
    chosen = [f for f in result.facts if any(c in f.source or f.source in c for c in cited)]
    if RISK_LEVEL_QUESTION_RE.search(question):
        chosen += [f for f in result.facts if f.section == FMEA_SECTION and f not in chosen]
    footer, items = qualification_footer(chosen, detect_language(question))
    return (answer.rstrip() + "\n" + footer if footer else answer), items
