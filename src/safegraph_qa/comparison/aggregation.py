"""Scores results with metrics and aggregates them for cross-pipeline comparison.

Works on any pipeline names and any metric names, so new pipelines and
metrics flow through without changes here.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from safegraph_qa.core.models import PipelineResult, Question
from safegraph_qa.evaluation.metrics import Metric, MetricScore

# Spread (max - min) across repeats above which a (pipeline, question) pair is
# flagged as inconsistent, per metric. 30 points of faithfulness is the
# threshold the original eval.py used for its INCONSISTENT flag.
DEFAULT_SPREAD_THRESHOLDS: Mapping[str, float] = {"citation_faithfulness_pct": 30.0}


@dataclass(frozen=True)
class EvaluatedResult:
    """A result together with every metric score computed for it."""

    result: PipelineResult
    scores: Mapping[str, MetricScore] = field(default_factory=dict)


@dataclass(frozen=True)
class Stats:
    """Descriptive statistics of a set of scores."""

    n: int
    mean: float
    min: float
    max: float
    stdev: float | None

    @classmethod
    def of(cls, values: Iterable[float | None]) -> Stats | None:
        """Summarizes the non-``None`` values, or returns ``None`` if there are none."""
        present = [v for v in values if v is not None]
        if not present:
            return None
        stdev = round(statistics.stdev(present), 2) if len(present) > 1 else None
        return cls(len(present), round(statistics.fmean(present), 2), min(present), max(present), stdev)

    @property
    def spread(self) -> float:
        """``max - min``."""
        return self.max - self.min


@dataclass(frozen=True)
class PipelineSummary:
    """Aggregate view of one pipeline across all questions and repeats."""

    pipeline: str
    runs: int
    failures: int
    latency: Stats | None
    metrics: Mapping[str, Stats | None]


@dataclass(frozen=True)
class Inconsistency:
    """A (pipeline, question) pair whose metric varies too much across repeats."""

    pipeline: str
    question_id: str
    metric: str
    stats: Stats


@dataclass(frozen=True)
class QuestionComparison:
    """Every pipeline's evaluated results for one question, side by side."""

    question: Question
    by_pipeline: Mapping[str, list[EvaluatedResult]]


@dataclass(frozen=True)
class ComparisonReport:
    """Everything needed to compare pipelines."""

    pipelines: list[str]
    metric_names: list[str]
    summaries: list[PipelineSummary]
    questions: list[QuestionComparison]
    inconsistencies: list[Inconsistency]


def evaluate_results(results: Iterable[PipelineResult], metrics: Sequence[Metric]) -> list[EvaluatedResult]:
    """Applies every metric to every successful result; failed runs get no scores."""
    evaluated = []
    for result in results:
        scores: dict[str, MetricScore] = {}
        if result.succeeded:
            for metric in metrics:
                scores.update(metric.evaluate(result))
        evaluated.append(EvaluatedResult(result, scores))
    return evaluated


def compare(evaluated: Sequence[EvaluatedResult],
            spread_thresholds: Mapping[str, float] = DEFAULT_SPREAD_THRESHOLDS) -> ComparisonReport:
    """Builds per-pipeline summaries, per-question views and inconsistency flags."""
    pipelines = list(dict.fromkeys(e.result.pipeline for e in evaluated))
    metric_names = list(dict.fromkeys(name for e in evaluated for name in e.scores))
    questions = _group_by_question(evaluated)
    return ComparisonReport(
        pipelines=pipelines,
        metric_names=metric_names,
        summaries=[_summarize(p, [e for e in evaluated if e.result.pipeline == p], metric_names) for p in pipelines],
        questions=questions,
        inconsistencies=_find_inconsistencies(questions, spread_thresholds),
    )


def _metric_values(evaluated: Iterable[EvaluatedResult], metric: str) -> list[float | None]:
    return [e.scores[metric].value for e in evaluated if metric in e.scores]


def _summarize(pipeline: str, evaluated: list[EvaluatedResult], metric_names: list[str]) -> PipelineSummary:
    succeeded = [e for e in evaluated if e.result.succeeded]
    return PipelineSummary(
        pipeline=pipeline,
        runs=len(evaluated),
        failures=len(evaluated) - len(succeeded),
        latency=Stats.of(e.result.latency_seconds for e in succeeded),
        metrics={m: Stats.of(_metric_values(succeeded, m)) for m in metric_names},
    )


def _group_by_question(evaluated: Sequence[EvaluatedResult]) -> list[QuestionComparison]:
    grouped: dict[str, tuple[Question, dict[str, list[EvaluatedResult]]]] = {}
    for item in evaluated:
        question = item.result.question
        _, by_pipeline = grouped.setdefault(question.id, (question, {}))
        by_pipeline.setdefault(item.result.pipeline, []).append(item)
    return [QuestionComparison(question, by_pipeline) for question, by_pipeline in grouped.values()]


def _find_inconsistencies(questions: list[QuestionComparison],
                          spread_thresholds: Mapping[str, float]) -> list[Inconsistency]:
    found = []
    for comparison in questions:
        for pipeline, runs in comparison.by_pipeline.items():
            for metric, threshold in spread_thresholds.items():
                stats = Stats.of(_metric_values(runs, metric))
                if stats is not None and stats.n > 1 and stats.spread > threshold:
                    found.append(Inconsistency(pipeline, comparison.question.id, metric, stats))
    return found
