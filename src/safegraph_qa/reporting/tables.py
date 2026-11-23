"""Tidy, analysis-ready tables built from evaluated results.

Every table is a list of flat dicts (one row each), so it can be written as CSV
and loaded with pandas, R, a spreadsheet, or pgfplotstable in LaTeX. Rows always
carry ``model`` and ``pipeline``, so tables from several models can simply be
concatenated and compared.

Statistics follow the paper's design: the *question* is the unit of analysis.
A question's score is the mean over its runs (repeats with different seeds);
for ``behavior_correct`` and ``delivered_correct_content`` a failed run counts
as 0, because the user got no answer. Means over questions come with
percentile-bootstrap 95% confidence intervals (questions resampled), and two
systems are compared with an exact McNemar test on the questions where at least
half of each system's runs pass.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from safegraph_qa.comparison.aggregation import EvaluatedResult
from safegraph_qa.core.models import PipelineResult, Question
from safegraph_qa.evaluation.metrics import expectation_for

Row = dict[str, Any]

# Scores where a failed run (no answer) counts as a failure instead of being skipped.
FAILURE_IS_ZERO = ("behavior_correct", "delivered_correct_content")
PAIRED_METRIC = "behavior_correct"
COMPARABLE = "comparable"
ALL = "all"


def model_of(result: PipelineResult) -> str:
    """The model that produced a result, from its recorded metadata."""
    generation = result.metadata.get("generation")
    if isinstance(generation, Mapping) and generation.get("model"):
        return str(generation["model"])
    return str(result.metadata.get("model") or "unknown")


def model_slug(model: str) -> str:
    """A directory-safe name for a model tag ("qwen3:4b-instruct" -> "qwen3-4b-instruct")."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "unknown"


def is_comparable(question: Question) -> bool:
    """Whether text retrieval and graph retrieval face identical expectations on ``question``."""
    return bool(question.expect) and expectation_for(question.expect, "corpus") == expectation_for(
        question.expect, "graph")


def metric_names(evaluated: Iterable[EvaluatedResult]) -> list[str]:
    """Every metric name, in order of first appearance."""
    return list(dict.fromkeys(name for item in evaluated for name in item.scores))


# ---------------------------------------------------------------------------------------- run level

def run_rows(evaluated: Sequence[EvaluatedResult]) -> list[Row]:
    """One row per pipeline run: identifiers, settings, cost, and every metric score."""
    names = metric_names(evaluated)
    rows = []
    for item in evaluated:
        result = item.result
        generation = result.metadata.get("generation") or {}
        usage = result.metadata.get("usage") or {}
        source = result.metadata.get("knowledge_source")
        row: Row = {
            "model": model_of(result),
            "model_digest": generation.get("model_digest"),
            "ollama_version": generation.get("ollama_version"),
            "pipeline": result.pipeline,
            "question_id": result.question.id,
            "category": result.question.category,
            "tags": ";".join(result.question.tags),
            "split": result.question.split,
            "run_index": result.run_index,
            "seed": generation.get("seed"),
            "temperature": generation.get("temperature"),
            "knowledge_source": source,
            "retrieval_scope": result.metadata.get("retrieval_scope"),
            "expected_behavior": expectation_for(result.question.expect, source).get("behavior", "answer")
            if result.question.expect else None,
            "succeeded": result.succeeded,
            "error": result.error,
            "latency_s": None if result.latency_seconds is None else round(result.latency_seconds, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "answer_chars": len(result.answer),
        }
        for name in names:
            score = item.scores.get(name)
            value = score.value if score is not None else None
            if value is None and not result.succeeded and name in FAILURE_IS_ZERO:
                value = 0.0
            row[name] = value
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------- question level

def question_rows(runs: Sequence[Row], questions: Mapping[str, Question], metrics: Sequence[str]) -> list[Row]:
    """One row per (model, pipeline, question): the mean of each metric over that question's runs."""
    grouped: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for row in runs:
        grouped[(row["model"], row["pipeline"], row["question_id"])].append(row)
    rows = []
    for (model, pipeline, qid), items in grouped.items():
        question = questions.get(qid)
        out: Row = {
            "model": model,
            "pipeline": pipeline,
            "question_id": qid,
            "category": items[0]["category"],
            "tags": items[0]["tags"],
            "split": items[0].get("split"),
            COMPARABLE: is_comparable(question) if question else None,
            "n_runs": len(items),
            "n_failed": sum(1 for r in items if not r["succeeded"]),
            "latency_s": _mean(r["latency_s"] for r in items),
        }
        for name in metrics:
            out[name] = _mean(r.get(name) for r in items)
        rows.append(out)
    return rows


# ------------------------------------------------------------------------------------ summaries

def subsets_of(row: Row) -> list[str]:
    """Every subset a question-level row belongs to.

    ``all``, ``comparable``, one per tag and, for a split question set, ``split:<name>`` and
    ``split:<name>|tag:<tag>`` (e.g. the test split's in_graph questions).
    """
    names = [ALL]
    if row.get(COMPARABLE):
        names.append(COMPARABLE)
    tags = [f"tag:{tag}" for tag in str(row.get("tags") or "").split(";") if tag]
    names += tags
    if row.get("split"):
        split = f"split:{row['split']}"
        names += [split, *(f"{split}|{tag}" for tag in tags)]
    return names


def summary_rows(questions: Sequence[Row], metrics: Sequence[str], n_boot: int = 10_000,
                 seed: int = 0) -> list[Row]:
    """Long-format means with bootstrap 95% CIs: one row per (model, pipeline, subset, metric)."""
    rng = np.random.default_rng(seed)
    plans: dict[tuple[int, int], np.ndarray] = {}
    cells: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in questions:
        for subset in subsets_of(row):
            for name in [*metrics, "latency_s"]:
                if row.get(name) is not None:
                    cells[(row["model"], row["pipeline"], subset, name)].append(float(row[name]))
    out = []
    for (model, pipeline, subset, name), values in cells.items():
        low, high = _bootstrap_ci(values, n_boot, rng, plans)
        out.append({"model": model, "pipeline": pipeline, "subset": subset, "metric": name,
                    "n_questions": len(values), "mean": round(float(np.mean(values)), 4),
                    "ci_low": low, "ci_high": high})
    return out


def category_rows(questions: Sequence[Row], metrics: Sequence[str]) -> list[Row]:
    """Long-format means per question category: one row per (model, pipeline, category, metric)."""
    cells: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in questions:
        for name in metrics:
            if row.get(name) is not None:
                cells[(row["model"], row["pipeline"], row["category"] or "uncategorized", name)].append(
                    float(row[name]))
    return [{"model": m, "pipeline": p, "category": c, "metric": n, "n_questions": len(v),
             "mean": round(float(np.mean(v)), 4)} for (m, p, c, n), v in cells.items()]


# ---------------------------------------------------------------------------------- paired tests

def paired_rows(questions: Sequence[Row], metric: str = PAIRED_METRIC) -> list[Row]:
    """Exact McNemar tests between systems on ``metric``, per subset.

    Pairs: every two pipelines of the same model, and the same pipeline across
    every two models. A question passes when at least half its runs pass.
    """
    passed: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    subsets: dict[str, set[str]] = defaultdict(set)
    for row in questions:
        if row.get(metric) is None:
            continue
        passed[(row["model"], row["pipeline"])][row["question_id"]] = row[metric] >= 0.5
        for subset in subsets_of(row):
            subsets[subset].add(row["question_id"])
    systems = sorted(passed)
    pairs = [(a, b) for i, a in enumerate(systems) for b in systems[i + 1:] if a[0] == b[0] or a[1] == b[1]]
    out = []
    for subset, ids in sorted(subsets.items()):
        for a, b in pairs:
            shared = sorted(ids & passed[a].keys() & passed[b].keys())
            if not shared:
                continue
            a_only = sum(passed[a][q] and not passed[b][q] for q in shared)
            b_only = sum(passed[b][q] and not passed[a][q] for q in shared)
            both = sum(passed[a][q] and passed[b][q] for q in shared)
            out.append({"metric": metric, "subset": subset, "comparison": "same model" if a[0] == b[0]
                        else "same pipeline", "model_a": a[0], "pipeline_a": a[1], "model_b": b[0],
                        "pipeline_b": b[1], "n_questions": len(shared), "a_only": a_only, "b_only": b_only,
                        "both": both, "neither": len(shared) - a_only - b_only - both,
                        "p_exact": round(mcnemar_exact(a_only, b_only), 6)})
    return out


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2 * tail / 2**n))


# --------------------------------------------------------------------------------------- helpers

def _mean(values: Iterable[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def _bootstrap_ci(values: Sequence[float], n_boot: int, rng: np.random.Generator,
                  plans: dict[tuple[int, int], np.ndarray]) -> tuple[float | None, float | None]:
    if len(values) < 2 or n_boot <= 0:
        return None, None
    data = np.asarray(values, dtype=float)
    key = (len(data), n_boot)
    if key not in plans:  # one resampling plan per sample size, reused across metrics and systems
        plans[key] = rng.integers(0, len(data), size=(n_boot, len(data)))
    means = data[plans[key]].mean(axis=1)
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)
