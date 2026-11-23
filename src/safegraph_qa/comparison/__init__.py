"""Comparison: evaluating, aggregating and reporting results across pipelines."""

from safegraph_qa.comparison.aggregation import ComparisonReport, EvaluatedResult, compare, evaluate_results
from safegraph_qa.comparison.report import render_markdown, report_to_dict

__all__ = ["ComparisonReport", "EvaluatedResult", "compare", "evaluate_results", "render_markdown", "report_to_dict"]
