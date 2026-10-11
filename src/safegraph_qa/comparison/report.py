"""Renders a ``ComparisonReport`` as Markdown (for people) or a dict (for JSON)."""

from __future__ import annotations

import dataclasses
from typing import Any

from safegraph_qa.comparison.aggregation import ComparisonReport, EvaluatedResult, Stats

ANSWER_PREVIEW_CHARS = 600


def _fmt(stats: Stats | None, digits: int = 1) -> str:
    if stats is None:
        return "n/a"
    text = f"{stats.mean:.{digits}f}"
    if stats.n == 1:
        return text
    return f"{text} (n={stats.n}, {stats.min:.{digits}f}–{stats.max:.{digits}f})"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def render_markdown(report: ComparisonReport, title: str = "Pipeline comparison") -> str:
    """Renders the summary, inconsistencies, and a per-question breakdown."""
    lines = [f"# {title}", "", "## Summary", ""]
    by_name = {s.pipeline: s for s in report.summaries}
    rows = [
        ["runs"] + [str(by_name[p].runs) for p in report.pipelines],
        ["failures"] + [str(by_name[p].failures) for p in report.pipelines],
        ["latency (s)"] + [_fmt(by_name[p].latency, 2) for p in report.pipelines],
    ]
    rows += [[m] + [_fmt(by_name[p].metrics.get(m)) for p in report.pipelines] for m in report.metric_names]
    lines += _table(["metric"] + report.pipelines, rows)
    lines += ["", "Values are means over successful runs (n, min–max when n > 1); n/a = not applicable."]

    if report.inconsistencies:
        lines += ["", "## Inconsistent across repeats", ""]
        lines += [
            f"- **{i.pipeline} / {i.question_id}** — {i.metric}: {i.stats.min:g}–{i.stats.max:g} "
            f"(mean {i.stats.mean}, n={i.stats.n})"
            for i in report.inconsistencies
        ]

    lines += ["", "## Per question"]
    for comparison in report.questions:
        question = comparison.question
        lines += ["", f"### {question.id}: {question.text}"]
        if question.note:
            lines.append(f"_Note: {question.note}_")
        for pipeline, runs in comparison.by_pipeline.items():
            lines += ["", f"**{pipeline}**", ""]
            lines += [_render_run(run) for run in runs]
    return "\n".join(lines) + "\n"


def _render_run(evaluated: EvaluatedResult) -> str:
    result = evaluated.result
    if not result.succeeded:
        return f"- run {result.run_index}: FAILED — {result.error}"
    scores = ", ".join(
        f"{name}={score.value:.4g}" for name, score in evaluated.scores.items() if score.value is not None
    )
    preview = result.answer[:ANSWER_PREVIEW_CHARS].replace("\n", " ")
    if len(result.answer) > ANSWER_PREVIEW_CHARS:
        preview += " …"
    latency = f"{result.latency_seconds:.2f}s" if result.latency_seconds is not None else "?"
    evidence = f"{len(result.evidence)} evidence item(s)"
    header = f"- run {result.run_index} ({latency}, {evidence}): {scores or 'no scores'}"
    return f"{header}\n  > {preview or '(empty answer)'}"


def report_to_dict(report: ComparisonReport) -> dict[str, Any]:
    """Machine-readable summary (per-run answers live in the results file)."""
    return {
        "pipelines": report.pipelines,
        "metric_names": report.metric_names,
        "summaries": [dataclasses.asdict(s) for s in report.summaries],
        "inconsistencies": [dataclasses.asdict(i) for i in report.inconsistencies],
        "per_question": [
            {
                "question_id": c.question.id,
                "question": c.question.text,
                "by_pipeline": {
                    pipeline: [
                        {"run_index": e.result.run_index, "error": e.result.error,
                         "scores": {name: s.value for name, s in e.scores.items()}}
                        for e in runs
                    ]
                    for pipeline, runs in c.by_pipeline.items()
                },
            }
            for c in report.questions
        ],
    }
