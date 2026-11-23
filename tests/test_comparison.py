import json

from safegraph_qa.comparison.aggregation import Stats, compare, evaluate_results
from safegraph_qa.comparison.report import render_markdown, report_to_dict
from safegraph_qa.core.models import PipelineResult, Question
from safegraph_qa.evaluation.metrics import MetricScore
from tests.conftest import make_result


class LengthMetric:
    """Toy metric: answer length, or None for one specific answer."""

    def evaluate(self, result):
        return {"length": MetricScore(None if result.answer == "skip" else float(len(result.answer)))}


def _results():
    q1, q2 = Question("q1", id="Q1"), Question("q2", id="Q2")
    return [
        make_result("aa", pipeline="a", question=q1, run_index=0, latency_seconds=1.0),
        make_result("a" * 40, pipeline="a", question=q1, run_index=1, latency_seconds=3.0),
        make_result("skip", pipeline="a", question=q2, latency_seconds=2.0),
        make_result("bbbb", pipeline="b", question=q1, latency_seconds=1.0),
        PipelineResult.failure("b", q2, "boom"),
    ]


def test_stats_ignores_none_and_handles_single_value():
    assert Stats.of([None, None]) is None
    single = Stats.of([4.0, None])
    assert (single.n, single.mean, single.stdev) == (1, 4.0, None)
    assert Stats.of([1.0, 3.0]).stdev == 1.41


def test_failed_results_get_no_scores():
    evaluated = evaluate_results(_results(), [LengthMetric()])
    assert evaluated[-1].scores == {}
    assert evaluated[0].scores["length"].value == 2.0


def test_compare_summarizes_per_pipeline():
    report = compare(evaluate_results(_results(), [LengthMetric()]))
    a, b = report.summaries
    assert report.pipelines == ["a", "b"] and report.metric_names == ["length"]
    assert (a.runs, a.failures, a.latency.mean, a.metrics["length"].n) == (3, 0, 2.0, 2)
    assert (b.runs, b.failures, b.metrics["length"].mean) == (2, 1, 4.0)


def test_compare_groups_by_question_and_flags_spread():
    report = compare(evaluate_results(_results(), [LengthMetric()]), spread_thresholds={"length": 30.0})
    assert [c.question.id for c in report.questions] == ["Q1", "Q2"]
    assert set(report.questions[0].by_pipeline) == {"a", "b"}
    [flag] = report.inconsistencies
    assert (flag.pipeline, flag.question_id, flag.stats.spread) == ("a", "Q1", 38.0)


def test_reports_render_markdown_and_json():
    report = compare(evaluate_results(_results(), [LengthMetric()]), spread_thresholds={"length": 30.0})
    markdown = render_markdown(report, title="T")
    assert markdown.startswith("# T")
    assert "| metric | a | b |" in markdown
    assert "Inconsistent across repeats" in markdown and "FAILED — boom" in markdown
    json.dumps(report_to_dict(report))  # serializable
