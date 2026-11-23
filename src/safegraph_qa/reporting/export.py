"""Writes the analysis-ready tables of a run, and combines runs of several models.

Layout written by ``compare`` (one directory per model)::

    results/<run>/
      <model-slug>/
        results.jsonl          raw answers, evidence and metadata (source of truth)
        report.md, report.json human-readable summary
        manifest.json          model, settings, question-set hash, code version, date
        tables/
          runs.csv             one row per run: ids, settings, cost, every metric
          question_scores.csv  one row per (model, pipeline, question): run means
          summary.csv          long: (model, pipeline, subset, metric) mean + 95% CI
          category_scores.csv  long: (model, pipeline, category, metric) mean
          paired_tests.csv     exact McNemar between systems, per subset
      combined/                the same tables over every model directory

All CSVs are UTF-8, comma-separated, with a header row; empty cells are missing
values. ``combine`` rebuilds ``combined/`` from the per-model
``question_scores.csv`` and ``runs.csv``, so models run on different days can
be compared without re-scoring.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from safegraph_qa import __version__
from safegraph_qa.comparison.aggregation import EvaluatedResult
from safegraph_qa.reporting.tables import (
    Row,
    category_rows,
    metric_names,
    model_of,
    paired_rows,
    question_rows,
    run_rows,
    summary_rows,
)

logger = logging.getLogger(__name__)

TABLES = ("runs", "question_scores", "summary", "category_scores", "paired_tests")
COMBINED_DIR = "combined"


def write_tables(evaluated: Sequence[EvaluatedResult], output: Path, n_boot: int = 10_000,
                 model: str | None = None) -> dict[str, Path]:
    """Writes every table for ``evaluated`` under ``output/tables``; returns their paths.

    ``model`` overrides the model recorded in each result (a dry run records
    "dry-run"), so per-model directories stay distinguishable when combined.
    """
    names = metric_names(evaluated)
    questions = {e.result.question.id: e.result.question for e in evaluated}
    runs = run_rows(evaluated)
    if model is not None:
        for row in runs:
            row["model"] = model
    by_question = question_rows(runs, questions, names)
    return _write_all(output / "tables", runs, by_question, names, n_boot)


def write_manifest(evaluated: Sequence[EvaluatedResult], output: Path, extra: dict[str, Any] | None = None) -> Path:
    """Records what produced the results: models, settings, question set, code version, date."""
    results = [e.result for e in evaluated]
    generation: dict[str, Any] = dict(
        next((r.metadata["generation"] for r in results if r.metadata.get("generation")), None) or {})
    questions = {r.question.id: r.question for r in results}
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "safegraph_qa_version": __version__,
        "git_commit": _git_commit(),
        "models": sorted({model_of(r) for r in results}),
        "generation_settings": {k: v for k, v in generation.items() if k != "seed"},
        "seeds": sorted({int(seed) for r in results
                         if (seed := (r.metadata.get("generation") or {}).get("seed")) is not None}),
        "pipelines": list(dict.fromkeys(r.pipeline for r in results)),
        "embedding_models": sorted({str(m) for r in results if (m := r.metadata.get("embedding_model"))}),
        "n_questions": len(questions),
        "question_set_sha256": _question_hash(questions.values()),
        "repeats": max((r.run_index for r in results), default=-1) + 1,
        "n_runs": len(results),
        "n_failed": sum(1 for r in results if not r.succeeded),
        **(extra or {}),
    }
    path = output / "manifest.json"
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def combine(run_dir: Path, n_boot: int = 10_000) -> dict[str, Path]:
    """Rebuilds ``run_dir/combined/`` from every ``run_dir/<model>/tables/``.

    Summary, category and paired tables are recomputed over all models (so
    cross-model tests are possible); run and question tables are concatenated.
    A question set whose hash differs between models is reported, since
    comparing models answered on different questions or expectations is wrong.
    """
    model_dirs = sorted(p.parent.parent for p in run_dir.glob("*/tables/question_scores.csv")
                        if p.parent.parent.name != COMBINED_DIR)
    if not model_dirs:
        raise FileNotFoundError(f"No */tables/question_scores.csv under {run_dir}")
    hashes = {d.name: _manifest(d).get("question_set_sha256") for d in model_dirs}
    if len(set(hashes.values()) - {None}) > 1:
        logger.warning("Models were evaluated on different question sets or expectations: %s", hashes)
    runs = [row for d in model_dirs for row in read_csv(d / "tables" / "runs.csv")]
    by_question = [row for d in model_dirs for row in read_csv(d / "tables" / "question_scores.csv")]
    names = [c for c in _columns(d / "tables" / "runs.csv" for d in model_dirs) if c in by_question[0]
             and c not in _ID_COLUMNS]
    paths = _write_all(run_dir / COMBINED_DIR, runs, by_question, names, n_boot)
    models_path = run_dir / COMBINED_DIR / "models.csv"
    write_csv(models_path, [{"model_dir": d.name, **_flat_manifest(_manifest(d))} for d in model_dirs])
    return {**paths, "models": models_path}


# ------------------------------------------------------------------------------------------- CSV I/O

def write_csv(path: Path, rows: Sequence[Row]) -> Path:
    """Writes ``rows`` with a header made of every key, in order of first appearance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(v) for k, v in row.items()})
    return path


def read_csv(path: Path) -> list[Row]:
    """Reads a table written by ``write_csv``, converting numbers and booleans back."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [{k: _parse(v) for k, v in row.items()} for row in csv.DictReader(handle)]


# ------------------------------------------------------------------------------------------ helpers

_ID_COLUMNS = {"model", "model_digest", "ollama_version", "pipeline", "question_id", "category", "tags", "split",
               "run_index", "seed", "temperature", "knowledge_source", "retrieval_scope", "expected_behavior",
               "succeeded", "error", "latency_s", "prompt_tokens", "completion_tokens", "answer_chars"}


def _write_all(folder: Path, runs: Sequence[Row], by_question: Sequence[Row], names: Sequence[str],
               n_boot: int) -> dict[str, Path]:
    return {
        "runs": write_csv(folder / "runs.csv", runs),
        "question_scores": write_csv(folder / "question_scores.csv", by_question),
        "summary": write_csv(folder / "summary.csv", summary_rows(by_question, names, n_boot)),
        "category_scores": write_csv(folder / "category_scores.csv", category_rows(by_question, names)),
        "paired_tests": write_csv(folder / "paired_tests.csv", paired_rows(by_question)),
    }


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _parse(text: str | None) -> Any:
    if text is None or text == "":
        return None
    if text in ("true", "false"):
        return text == "true"
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() and "." not in text and "e" not in text.lower() else number


def _columns(paths: Any) -> list[str]:
    columns: list[str] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            columns += next(csv.reader(handle), [])
    return list(dict.fromkeys(columns))


def _question_hash(questions: Any) -> str:
    payload = sorted(json.dumps({"id": q.id, "text": q.text, "expect": q.expect}, sort_keys=True, default=str)
                     for q in questions)
    return hashlib.sha256("\n".join(payload).encode("utf-8")).hexdigest()


def _manifest(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _flat_manifest(manifest: dict[str, Any]) -> Row:
    flat: Row = {}
    for key, value in manifest.items():
        items = value.items() if isinstance(value, dict) else [(None, value)]
        for sub, item in items:
            name = f"{key}.{sub}" if sub is not None else key
            flat[name] = ";".join(str(v) for v in item) if isinstance(item, list) else item
    return flat


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None
