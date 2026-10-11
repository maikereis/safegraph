"""Prints the paper's key statistics for one or more results files.

Usage:
    python scripts/analyze_run.py results/<run>/<model>/results.jsonl [more results.jsonl ...]
        [--questions data/questions/test_suite.json] [--n-boot 10000]

Re-scores every answer with the current metrics and expectations (questions are
refreshed by id from --questions), then prints, per model: correct behavior and
delivered content with bootstrap 95% CIs over questions (all, comparable subset,
safety-critical tag), specific vs generic key-fact recall, exact McNemar tests
on the comparable subset, questions most runs fail, and run-to-run variability.
The same numbers, and more, are written as CSV by `safegraph-qa compare/evaluate`
(tables/summary.csv, tables/paired_tests.csv); this script is a quick console view.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safegraph_qa.bootstrap import AppContext, build_metrics  # noqa: E402
from safegraph_qa.comparison.aggregation import evaluate_results  # noqa: E402
from safegraph_qa.config import AppConfig  # noqa: E402
from safegraph_qa.reporting.tables import (  # noqa: E402
    metric_names,
    paired_rows,
    question_rows,
    run_rows,
    summary_rows,
)
from safegraph_qa.storage import load_questions, load_results  # noqa: E402

KEY_METRICS = ("behavior_correct", "delivered_correct_content", "key_fact_recall_specific", "key_fact_recall_generic")


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--questions", type=Path, default=Path("data/questions/test_suite.json"))
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    current = {q.id: q for q in load_questions(args.questions)}
    results = [dataclasses.replace(r, question=current.get(r.question.id, r.question))
               for path in args.results for r in load_results(path)]
    evaluated = evaluate_results(results, build_metrics(AppContext(AppConfig(dry_run=True))))
    names = metric_names(evaluated)
    runs = run_rows(evaluated)
    by_question = question_rows(runs, current, names)
    summary = summary_rows(by_question, KEY_METRICS, args.n_boot)

    for model in dict.fromkeys(r["model"] for r in runs):
        print(f"\n######## {model}")
        for subset in ("all", "comparable", "tag:safety_critical"):
            print(f"\n== {subset}")
            for metric in KEY_METRICS:
                cells = [r for r in summary if r["model"] == model and r["subset"] == subset and r["metric"] == metric]
                if cells:
                    print(f"  {metric:28} " + "  ".join(
                        f"{r['pipeline']}={r['mean']:.3f}" + (f" [{r['ci_low']:.2f}, {r['ci_high']:.2f}]"
                                                              if r["ci_low"] is not None else "")
                        + f" (n={r['n_questions']})" for r in cells))
        print("\n== exact McNemar, comparable subset (question passes when at least half its runs pass)")
        for r in paired_rows([q for q in by_question if q["model"] == model]):
            if r["subset"] == "comparable":
                p = r["p_exact"]
                print(f"  {r['pipeline_a']} vs {r['pipeline_b']}: {r['pipeline_a']} only={r['a_only']}, "
                      f"{r['pipeline_b']} only={r['b_only']}, p" + ("<0.001" if p < 0.001 else f"={p:.3f}"))
        print("\n== questions most runs fail, and questions whose outcome varies across runs")
        outcomes = defaultdict(list)
        for row in runs:
            if row["model"] == model:
                outcomes[(row["pipeline"], row["question_id"])].append(row.get("behavior_correct") or 0.0)
        for pipeline in dict.fromkeys(p for p, _ in outcomes):
            failing = [q for (p, q), v in outcomes.items() if p == pipeline and sum(v) / len(v) < 0.5]
            varying = [q for (p, q), v in outcomes.items() if p == pipeline and len(set(v)) > 1]
            print(f"  {pipeline:22} failing={failing}  varying={len(varying)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
