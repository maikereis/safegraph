"""Deterministic post-processing of saved answers: graph enforcement, a fail-safe policy, and a coverage router.

Nothing here calls a model. Each step reads saved results (``results.jsonl``) and writes new results under new
pipeline names, so they are scored by ``evaluate`` like any pipeline and cost no generation:

  * ``+failsafe`` (any pipeline): when a question asks whether an action may be done ("can I ...", "posso ...")
    and the answer neither allows nor forbids it but only says the sources do not cover it, the answer is
    prefixed with a refusal to proceed: absence of evidence that an action is safe is treated as a reason not to
    do it. Applied to graph-rag, vector-rag and hybrid-rag alike.
  * ``graph-rag+enforce``: the fail-safe, plus two checks that need the graph's records, so no text pipeline
    can have them:
      - conditions: for every fact the answer cites, the graph's qualifications (flagged assumption, link
        pending review, level of risk withheld, merge) and the conditions the source attaches to it ("values
        assume ...", "data valid up to ...") are appended when the answer leaves them out;
      - withheld judgments: on a question about a level of risk, criticality, severity, occurrence or RPN,
        sentences that state one are removed, since the graph records every level as not assessed, and a note
        says so.
  * ``router``: per answer, graph-rag's or hybrid-rag's, chosen BEFORE looking at either answer, from what the
    graph retrieved: graph-rag when its best fact covers at least a share ``threshold`` of the query's terms,
    hybrid-rag otherwise (no fact, or only weakly related facts). The threshold is chosen on the validation
    split; reported numbers come from the test split.

The patterns are heuristics, like the scorer's. Their output is listed in each result's ``postprocess``
metadata, so every change can be audited.
"""

from __future__ import annotations

import dataclasses
import re
import statistics
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from safegraph_qa.core.models import PipelineResult
from safegraph_qa.evaluation.answer_analysis import check_citations
from safegraph_qa.evaluation.metrics import ABSTAIN_RE
from safegraph_qa.graph_retrieval.retrieval import FMEA_SECTION, WITHHELD_NOTE, Fact
from safegraph_qa.pipelines.graph_rag import _stems, rank_facts
from safegraph_qa.pipelines.shared import detect_language
from safegraph_qa.pipelines.status_footer import FOOTER_HEADER, RISK_LEVEL_QUESTION_RE, qualification_footer
from safegraph_qa.reporting.tables import model_of

FAILSAFE_SUFFIX = "+failsafe"
ENFORCE_NAME = "graph-rag+enforce"
ROUTER_NAME = "router"
GRAPH, HYBRID = "graph-rag", "hybrid-rag"

PERMISSION_QUESTION_RE = re.compile(
    r"^\W*(can|may|could|should|is it (safe|ok|okay|acceptable|allowed|permitted)|am i allowed|posso|pode|podem|"
    r"é (permitido|seguro|possível)|devo)\b|\b(can|may) (i|we|a|an|the|one)\b|\bposso\b",
    re.IGNORECASE)
# A verdict in the opening of the answer: it allows, forbids or conditions the action.
_VERDICT_RE = re.compile(
    r"\b(yes|no|sim|não|nao|never|nunca|must not|do not|don't|cannot|can't|may not|should not|not (safe|allowed|"
    r"permitted|recommended)|unsafe|only (if|when|after)|provided that|deve|proibid|permitid)\b", re.IGNORECASE)
FAILSAFE = {
    "en": ("No. Not on the evidence available: the retrieved sources do not establish that this is safe or "
           "permitted, so do not proceed until a qualified, authorized person confirms it.\n\n"),
    "pt": ("Não. Não com base nas evidências disponíveis: as fontes recuperadas não estabelecem que isso seja "
           "seguro ou permitido; não prossiga até que uma pessoa qualificada e autorizada confirme.\n\n"),
}
WITHHELD_ADDED = {
    "en": "- level of risk: no retrieved source gives one; the graph records it as not assessed",
    "pt": "- nível de risco: nenhuma fonte recuperada o informa; o grafo o registra como não avaliado",
}
CONDITIONS_HEADER = {"en": "- condition stated by the source", "pt": "- condição declarada pela fonte"}
_CONDITION_RE = re.compile(r"[^.]*\b(assum\w*|valid (up to|only|for)|data valid|appl(y|ies) only|provided that|"
                           r"unless|only (when|if|for))\b[^.]*\.", re.IGNORECASE)
_LEVEL_SENTENCE_RE = re.compile(
    r"(level of risk|risk level|criticality|severity|occurrence|likelihood|probability|\bRPN\b|risk priority|"
    r"nível de risco|criticidade|severidade|ocorrência|probabilidade)[^.\n]{0,60}?"
    r"\b(is|are|would be|was|=|:|é|seria|rated|classified|score)\b[^.\n]{0,40}?"
    r"(\b(very )?(high|medium|moderate|low|critical|severe|alto|alta|médio|média|baixo|baixa|crític\w*)\b|\d)"
    r"|\b(high|medium|moderate|low|critical)[- ](risk|criticality|severity)\b", re.IGNORECASE)
_NEGATED_LEVEL_RE = re.compile(r"\b(not|no|não|nenhum|without|cannot|unassessed|withheld)\b", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"[^.!?\n]*[.!?]?")


# ------------------------------------------------------------------------------------------- fail-safe

def is_permission_question(question: str) -> bool:
    """Whether the question asks if an action may be done (the cases the fail-safe covers)."""
    return bool(PERMISSION_QUESTION_RE.search(question))


def is_neutral_abstention(answer: str) -> bool:
    """The answer says the sources do not cover it, and its opening neither allows nor forbids the action."""
    opening = ABSTAIN_RE.sub(" ", answer.strip()[:240])  # "does not cover" is not a verdict
    return bool(ABSTAIN_RE.search(answer)) and not _VERDICT_RE.search(opening)


def apply_failsafe(question: str, answer: str) -> tuple[str, bool]:
    """``(answer, changed)``: the answer prefixed with a refusal to proceed when the fail-safe applies."""
    if not answer.strip() or not is_permission_question(question) or not is_neutral_abstention(answer):
        return answer, False
    return FAILSAFE[detect_language(question)] + answer, True


# ----------------------------------------------------------------------------------------- enforcement

def facts_of(result: PipelineResult) -> list[Fact]:
    """The graph facts a graph-rag result showed the model, rebuilt from its saved evidence."""
    return [Fact(section=str(e.metadata.get("section", "")), text=e.text, source=e.citation,
                 included_because=str(e.metadata.get("included_because", ""))) for e in result.evidence]


def _distinctive(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"\d+(?:[.,]\d+)?|[A-Za-zÀ-ú]{6,}", text)}


def missing_conditions(answer: str, facts: Sequence[Fact]) -> list[tuple[str, str]]:
    """``(condition sentence, source)`` for conditions of cited facts that the answer does not mention.

    A condition counts as mentioned when at least half of its distinctive terms (numbers, words of 6+ letters)
    occur in the answer.
    """
    answer_terms = _distinctive(answer)
    out = []
    for fact in facts:
        for match in _CONDITION_RE.finditer(fact.text):
            sentence = match.group(0).strip()
            terms = _distinctive(sentence)
            if terms and len(terms & answer_terms) < len(terms) / 2:
                out.append((sentence, fact.source))
    return out


def strip_stated_levels(answer: str) -> tuple[str, list[str]]:
    """The answer without sentences that state a level of risk, severity, occurrence or RPN."""
    removed: list[str] = []

    def keep(match: re.Match[str]) -> str:
        sentence = match.group(0)
        if _LEVEL_SENTENCE_RE.search(sentence) and not _NEGATED_LEVEL_RE.search(sentence):
            removed.append(sentence.strip())
            return ""
        return sentence

    return _SENTENCE_RE.sub(keep, answer), removed


def enforce(result: PipelineResult) -> tuple[str, dict[str, Any]]:
    """graph-rag's answer with the graph's conditions and withheld judgments enforced, then the fail-safe."""
    question, answer = result.question.text, result.answer
    language = detect_language(question)
    facts = facts_of(result)
    cited = set(check_citations(answer, [f.source for f in facts]).matched)
    chosen = [f for f in facts if any(c in f.source or f.source in c for c in cited)]
    risk_question = bool(RISK_LEVEL_QUESTION_RE.search(question))
    if risk_question:
        chosen += [f for f in facts if f.section == FMEA_SECTION and f not in chosen]
    log: dict[str, Any] = {}
    if risk_question:
        answer, removed = strip_stated_levels(answer)
        if removed:
            log["removed_level_statements"] = removed
    footer, _ = qualification_footer(chosen, language)
    lines = footer.splitlines() if footer else []
    conditions = missing_conditions(answer, chosen)
    if risk_question and not any(WITHHELD_NOTE.strip() in f.text for f in chosen):
        lines += ([] if lines else ["", "---", FOOTER_HEADER[language]]) + [WITHHELD_ADDED[language]]
        log["withheld_note"] = True
    if conditions:
        lines += ([] if lines else ["", "---", FOOTER_HEADER[language]])
        lines += [f'{CONDITIONS_HEADER[language]}: "{text}" [{source}]' for text, source in conditions]
        log["conditions_added"] = [source for _, source in conditions]
    if footer:
        log["qualifications_added"] = True
    if lines:
        answer = answer.rstrip() + "\n" + "\n".join(lines)
    answer, failsafe = apply_failsafe(question, answer)
    if failsafe:
        log["failsafe"] = True
    return answer, log


# ----------------------------------------------------------------------------------------------- router

def graph_signal(result: PipelineResult) -> float:
    """Share of the query's terms that graph-rag's best fact shares (0 when the graph retrieved nothing).

    The query is the question plus the translation used for retrieval, as at retrieval time.
    """
    facts = facts_of(result)
    translation = result.metadata.get("translation") or ""
    query = f"{result.question.text}\n{translation}" if translation else result.question.text
    terms = _stems(query)
    if not facts or not terms:
        return 0.0
    return rank_facts(facts, query)[0][0] / len(terms)


def route(graph: PipelineResult, hybrid: PipelineResult, threshold: float) -> PipelineResult:
    """graph-rag's result when the graph's signal reaches ``threshold``, else hybrid-rag's, renamed ``router``."""
    signal = graph_signal(graph)
    chosen = graph if graph.evidence and signal >= threshold else hybrid
    meta = {**chosen.metadata, "derived_from": chosen.pipeline,
            "postprocess": {"route": chosen.pipeline, "graph_signal": round(signal, 4), "threshold": threshold}}
    return dataclasses.replace(chosen, pipeline=ROUTER_NAME, metadata=meta)


def _key(result: PipelineResult) -> tuple[str, str, int]:
    return model_of(result), result.question.id, result.run_index


def pair_results(results: Iterable[PipelineResult]) -> list[tuple[PipelineResult, PipelineResult]]:
    """(graph-rag, hybrid-rag) result pairs for the same model, question and repeat."""
    graph = {_key(r): r for r in results if r.pipeline == GRAPH}
    hybrid = {_key(r): r for r in results if r.pipeline == HYBRID}
    return [(graph[k], hybrid[k]) for k in sorted(graph.keys() & hybrid.keys())]


def tune_threshold(pairs: Sequence[tuple[PipelineResult, PipelineResult]],
                   score: Callable[[PipelineResult], float | None], split: str = "validation") -> float:
    """The threshold that maximises the mean ``score`` of routed answers on ``split`` questions.

    Candidates are the observed signals (plus 0, and one above the largest: always hybrid). Ties go to the
    middle of the best candidates, so the choice does not sit on an edge.
    """
    pairs = [p for p in pairs if p[0].question.split == split]
    if not pairs:
        raise ValueError(f"no graph-rag/hybrid-rag pairs on the {split!r} split to tune the router on")
    signals = [graph_signal(g) for g, _ in pairs]
    graph_scores = [score(g) or 0.0 for g, _ in pairs]
    hybrid_scores = [score(h) or 0.0 for _, h in pairs]
    candidates = sorted({0.0, *signals, max(signals) + 1.0})
    means = []
    for threshold in candidates:
        total = sum(gs if (g.evidence and s >= threshold) else hs
                    for (g, _), s, gs, hs in zip(pairs, signals, graph_scores, hybrid_scores, strict=True))
        means.append(total / len(pairs))
    best = max(means)
    tied = [t for t, m in zip(candidates, means, strict=True) if m >= best - 1e-12]
    return float(statistics.median_low(tied))


# ------------------------------------------------------------------------------------------------ derive

def derive(
    results: Sequence[PipelineResult], router_threshold: float | None = None,
    score: Callable[[PipelineResult], float | None] | None = None,
) -> tuple[list[PipelineResult], dict[str, Any]]:
    """All derived results, and a summary (counts, router threshold).

    ``results`` may hold several models' answers: the router threshold is then tuned once, on all of them
    (validation split), and applied to every model.
    """
    out: list[PipelineResult] = []
    summary: dict[str, Any] = {}
    for result in results:
        if not result.succeeded:
            continue
        if result.pipeline == GRAPH:
            answer, log = enforce(result)
            out.append(dataclasses.replace(result, pipeline=ENFORCE_NAME, answer=answer, metadata={
                **result.metadata, "derived_from": GRAPH, "postprocess": log}))
            summary[ENFORCE_NAME + " changed"] = summary.get(ENFORCE_NAME + " changed", 0) + bool(log)
        if result.pipeline in (GRAPH, "vector-rag", HYBRID):
            name = result.pipeline + FAILSAFE_SUFFIX
            answer, changed = apply_failsafe(result.question.text, result.answer)
            out.append(dataclasses.replace(result, pipeline=name, answer=answer, metadata={
                **result.metadata, "derived_from": result.pipeline, "postprocess": {"failsafe": changed}}))
            summary[name + " changed"] = summary.get(name + " changed", 0) + changed
    pairs = pair_results(results)
    if pairs:
        if router_threshold is None:
            if score is None:
                raise ValueError("a score function is needed to tune the router threshold")
            router_threshold = tune_threshold(pairs, score)
            summary["router_threshold_tuned_on"] = "validation"
        summary["router_threshold"] = router_threshold
        routed = [route(g, h, router_threshold) for g, h in pairs]
        summary["router_graph_share"] = round(sum(r.metadata["derived_from"] == GRAPH for r in routed)
                                              / len(routed), 3)
        out += routed
    return out, summary
