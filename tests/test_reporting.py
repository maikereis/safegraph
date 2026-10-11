"""Analysis-ready tables: run/question rows, summaries with CIs, paired tests, CSV round trip, combine."""

import json

import pytest

from safegraph_qa.comparison.aggregation import EvaluatedResult
from safegraph_qa.core.models import Question
from safegraph_qa.evaluation.metrics import MetricScore
from safegraph_qa.reporting.export import combine, read_csv, write_csv, write_manifest, write_tables
from safegraph_qa.reporting.tables import (
    mcnemar_exact,
    model_slug,
    paired_rows,
    question_rows,
    run_rows,
    summary_rows,
)
from tests.conftest import make_result

COMPARABLE = Question("q1", id="Q1", category="lookup", tags=("safety_critical",),
                      expect={"default": {"behavior": "answer", "must_include": ["x"]}})
GRAPH_ONLY = Question("q2", id="Q2", category="lookup",
                      expect={"default": {"behavior": "answer"}, "graph": {"behavior": "abstain"}})


def _evaluated(model, pipeline, question, correct, run_index=0, failed=False):
    generation = {"model": model, "seed": 42 + run_index}
    result = make_result(pipeline=pipeline, question=question, run_index=run_index,
                         answer="" if failed else "a", metadata={"model": model, "generation": generation})
    if failed:
        result = type(result).failure(pipeline, question, "boom", run_index)
        result = type(result)(**{**result.__dict__, "metadata": {"model": model}})
        return EvaluatedResult(result, {})
    return EvaluatedResult(result, {"behavior_correct": MetricScore(float(correct)),
                                    "key_fact_recall": MetricScore(None)})


def _questions(rows):
    return {q.id: q for q in (COMPARABLE, GRAPH_ONLY)}


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(18, 0) == pytest.approx(2 / 2**18)
    assert mcnemar_exact(2, 6) == pytest.approx(0.2890625)


def test_model_slug():
    assert model_slug("qwen3:4b-instruct-2507-q4_K_M") == "qwen3-4b-instruct-2507-q4_K_M"
    assert model_slug("llama3.1:8b / test") == "llama3.1-8b-test"


def test_failed_runs_count_as_failures_for_behavior_but_not_other_metrics():
    evaluated = [_evaluated("m", "p", COMPARABLE, True, 0), _evaluated("m", "p", COMPARABLE, None, 1, failed=True)]
    runs = run_rows(evaluated)
    assert [r["behavior_correct"] for r in runs] == [1.0, 0.0]
    assert runs[0]["seed"] == 42 and runs[1]["succeeded"] is False
    (row,) = question_rows(runs, _questions(runs), ["behavior_correct", "key_fact_recall"])
    assert row["behavior_correct"] == 0.5 and row["n_failed"] == 1 and row["key_fact_recall"] is None
    assert row["comparable"] is True


def test_summary_has_subsets_and_confidence_intervals():
    evaluated = [_evaluated("m", "p", q, c) for q, c in ((COMPARABLE, True), (GRAPH_ONLY, False))]
    runs = run_rows(evaluated)
    rows = summary_rows(question_rows(runs, _questions(runs), ["behavior_correct"]), ["behavior_correct"], 200)
    by_subset = {r["subset"]: r for r in rows if r["metric"] == "behavior_correct"}
    assert set(by_subset) == {"all", "comparable", "tag:safety_critical"}
    assert by_subset["all"]["mean"] == 0.5 and by_subset["all"]["n_questions"] == 2
    assert 0 <= by_subset["all"]["ci_low"] <= 0.5 <= by_subset["all"]["ci_high"] <= 1
    assert by_subset["comparable"]["ci_low"] is None  # one question: no CI


def test_paired_tests_cover_pipelines_within_a_model_and_one_pipeline_across_models():
    evaluated = [_evaluated(m, p, q, c) for m, p, q, c in [
        ("a", "graph", COMPARABLE, 1), ("a", "graph", GRAPH_ONLY, 1),
        ("a", "text", COMPARABLE, 0), ("a", "text", GRAPH_ONLY, 0),
        ("b", "graph", COMPARABLE, 0), ("b", "graph", GRAPH_ONLY, 1)]]
    runs = run_rows(evaluated)
    rows = [r for r in paired_rows(question_rows(runs, _questions(runs), ["behavior_correct"])) if r["subset"] == "all"]
    pairs = {(r["model_a"], r["pipeline_a"], r["model_b"], r["pipeline_b"]): r for r in rows}
    assert set(pairs) == {("a", "graph", "a", "text"), ("a", "graph", "b", "graph")}  # never b-graph vs a-text
    assert pairs[("a", "graph", "a", "text")]["a_only"] == 2
    assert pairs[("a", "graph", "b", "graph")]["comparison"] == "same pipeline"


def test_csv_round_trip_keeps_types(tmp_path):
    path = write_csv(tmp_path / "t.csv", [{"a": 1, "b": 0.5, "c": None, "d": True, "e": "x"}, {"a": 2, "f": "late"}])
    assert read_csv(path) == [{"a": 1, "b": 0.5, "c": None, "d": True, "e": "x", "f": None},
                              {"a": 2, "b": None, "c": None, "d": None, "e": None, "f": "late"}]


def test_write_and_combine_across_models(tmp_path, caplog):
    for model in ("m1", "m2"):
        evaluated = [_evaluated(model, "graph", q, c) for q, c in ((COMPARABLE, True), (GRAPH_ONLY, model == "m1"))]
        write_tables(evaluated, tmp_path / model, n_boot=50)
        write_manifest(evaluated, tmp_path / model, {"command": "test"})
    manifest = json.loads((tmp_path / "m1" / "manifest.json").read_text())
    assert manifest["models"] == ["m1"] and manifest["seeds"] == [42] and len(manifest["question_set_sha256"]) == 64
    paths = combine(tmp_path, n_boot=50)
    summary = read_csv(paths["summary"])
    means = {(r["model"], r["subset"]): r["mean"] for r in summary if r["metric"] == "behavior_correct"}
    assert means[("m1", "all")] == 1.0 and means[("m2", "all")] == 0.5
    assert {r["model_dir"] for r in read_csv(paths["models"])} == {"m1", "m2"}
    assert any(r["comparison"] == "same pipeline" for r in read_csv(paths["paired_tests"]))
