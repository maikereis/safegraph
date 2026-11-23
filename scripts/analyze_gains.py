"""Per-model gain of one pipeline over another, its consistency across models, and coverage-oracle bounds.

Usage:
    python scripts/analyze_gains.py results/final/combined/tables/question_scores.csv \
        [--a graph-rag] [--b vector-rag] [--subset in_graph] [--split test] [--out results/final/gains]

Reads the question-level table (one row per model, pipeline and question: the mean over repeats) and writes
``gains.json`` and, when matplotlib is installed, ``gain_by_model.pdf``:

  * gain per model: mean over the subset's questions of (a - b) on ``behavior_correct``, with a 95% bootstrap CI
    that resamples questions (the questions are the sample; the models are fixed);
  * pooled gain: the same over the per-question gain averaged across models;
  * model x method interaction: a permutation test of whether the gain differs between models. Under the null,
    a question's gains are exchangeable across models, so they are shuffled among models within each question;
    the statistic is the variance of the per-model mean gains. A large p-value means the data show no
    model-dependence of the gain (it does not prove the gain is equal);
  * coverage oracle: per model, the score obtained by taking, in each coverage group (in_graph, not_in_graph,
    not_in_sources), the pipeline with the best pooled score in that group. It needs the coverage labels, which
    a deployed system does not have, so it is a counterfactual upper bound for a coverage-based router; the
    per-question oracle (best pipeline per question) is given for scale.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

COVERAGE = ("in_graph", "not_in_graph", "not_in_sources")
METRIC = "behavior_correct"


def load(path: Path, split: str | None) -> dict[tuple[str, str], dict[str, float]]:
    """``{(model, pipeline): {question_id: score}}``, restricted to a split when the table has one."""
    table: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get(METRIC) in ("", None):
                continue
            if split and row.get("split") not in (split,):
                continue
            table[(row["model"], row["pipeline"])][row["question_id"]] = float(row[METRIC])
    return table


def tags_of(path: Path) -> dict[str, set[str]]:
    """Each question's tags."""
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["question_id"]: set(row["tags"].split(";")) for row in csv.DictReader(handle)}


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n: int = 10_000) -> tuple[float, float]:
    """95% percentile CI of the mean, resampling the entries of ``values``."""
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def interaction_test(gains: np.ndarray, rng: np.random.Generator, n: int = 10_000) -> dict[str, float]:
    """Permutation test of model-dependence; ``gains`` is models x questions."""
    def statistic(matrix: np.ndarray) -> float:
        return float(matrix.mean(axis=1).var())

    observed = statistic(gains)
    count = 0
    for _ in range(n):
        shuffled = np.take_along_axis(gains, rng.permuted(np.tile(np.arange(gains.shape[0]), (gains.shape[1], 1)),
                                                           axis=1).T, axis=0)
        count += statistic(shuffled) >= observed - 1e-15
    return {"statistic_var_of_model_means": observed, "p_value": (count + 1) / (n + 1), "permutations": n}


def plot(out: dict, path: Path) -> None:
    """Dot plot of the per-model gains with their CIs, and the pooled gain (needs matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = sorted(out["per_model"].items(), key=lambda kv: kv[1]["gain"])
    labels = [m for m, _ in rows] + ["pooled (mean over models)"]
    gains = [v["gain"] for _, v in rows] + [out["pooled"]["gain"]]
    cis = [v["ci95"] for _, v in rows] + [out["pooled"]["ci95"]]
    fig, ax = plt.subplots(figsize=(3.4, 0.28 * len(labels) + 0.7))
    for y, (g, (low, high)) in enumerate(zip(gains, cis, strict=True)):
        last = y == len(labels) - 1
        ax.plot([low, high], [y, y], color="#0d366b" if last else "#2a78d6", lw=2, solid_capstyle="round")
        ax.plot(g, y, marker="D", ms=5 if last else 4, color="#0d366b" if last else "#2a78d6",
                mec="white", mew=0.8)
        ax.annotate(f"{g:+.2f}", (high, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5,
                    color="#52514e")
    ax.axvline(0, color="#52514e", lw=0.6)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel(f"gain in behaviour correct, {out['a']} - {out['b']}\n({out['subset']}, n = {out['n_questions']}"
                  " questions, 95% bootstrap CI)", fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlim(min(0.0, min(c[0] for c in cis)) - 0.05, max(c[1] for c in cis) + 0.18)
    ax.grid(axis="x", color="#e4e3df", lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    """Writes gains.json (and the figure)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scores", type=Path)
    parser.add_argument("--a", default="graph-rag")
    parser.add_argument("--b", default="vector-rag")
    parser.add_argument("--subset", default="in_graph", help="Tag defining the questions of the gain (or 'all')")
    parser.add_argument("--split", help="Only this split (validation/test), when the table has a split column")
    parser.add_argument("--exclude", nargs="*", default=(), help="Question ids to leave out (e.g. T01-T36)")
    parser.add_argument("--oracle-pipelines", nargs="+", default=("graph-rag", "vector-rag", "no-context"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    rng = np.random.default_rng(20261120)
    table, tags = load(args.scores, args.split), tags_of(args.scores)
    table = {k: {q: v for q, v in qs.items() if q not in set(args.exclude)} for k, qs in table.items()}
    models = sorted({m for m, p in table if p == args.a} & {m for m, p in table if p == args.b})
    if not models:
        raise SystemExit(f"no scored {args.a} and {args.b} rows in {args.scores} (split {args.split})")
    questions = sorted(q for q in set.intersection(*(set(table[(m, args.a)]) & set(table[(m, args.b)])
                                                     for m in models))
                       if args.subset == "all" or args.subset in tags[q])
    gains = np.array([[table[(m, args.a)][q] - table[(m, args.b)][q] for q in questions] for m in models])
    out: dict[str, object] = {"a": args.a, "b": args.b, "subset": args.subset, "split": args.split,
                              "n_questions": len(questions), "metric": METRIC, "per_model": {}}
    for m, row in zip(models, gains, strict=True):
        low, high = bootstrap_ci(row, rng)
        out["per_model"][m] = {"gain": float(row.mean()), "ci95": [low, high],  # type: ignore[index]
                               "a": float(np.mean([table[(m, args.a)][q] for q in questions])),
                               "b": float(np.mean([table[(m, args.b)][q] for q in questions]))}
    pooled = gains.mean(axis=0)
    out["pooled"] = {"gain": float(pooled.mean()), "ci95": list(bootstrap_ci(pooled, rng)),
                     "range_over_models": [float(gains.mean(axis=1).min()), float(gains.mean(axis=1).max())]}
    out["interaction"] = interaction_test(gains, rng)

    # coverage oracle over every question the oracle pipelines share
    pipes = [p for p in args.oracle_pipelines if all((m, p) in table for m in models)]
    shared = sorted(set.intersection(*(set(table[(m, p)]) for m in models for p in pipes)))
    group = {q: next(t for t in COVERAGE if t in tags[q]) for q in shared}
    best = {}
    for g in COVERAGE:
        qs = [q for q in shared if group[q] == g]
        if qs:
            pooled_means = {p: np.mean([table[(m, p)][q] for m in models for q in qs]) for p in pipes}
            best[g] = max(pooled_means, key=pooled_means.__getitem__)
    oracle = {}
    for m in models:
        by_group = np.mean([table[(m, best[group[q]])][q] for q in shared])
        per_question = np.mean([max(table[(m, p)][q] for p in pipes) for q in shared])
        oracle[m] = {"coverage_oracle": float(by_group), "question_oracle": float(per_question),
                     **{p: float(np.mean([table[(m, p)][q] for q in shared])) for p in pipes}}
    out["oracle"] = {"pipelines": pipes, "n_questions": len(shared), "best_per_group": best, "per_model": oracle,
                     "pooled": {k: float(np.mean([o[k] for o in oracle.values()]))
                                for k in next(iter(oracle.values()))}}
    target = args.out or args.scores.parent
    target.mkdir(parents=True, exist_ok=True)
    (target / "gains.json").write_text(json.dumps(out, indent=2))
    plot(out, target / "gain_by_model.pdf")
    print(json.dumps({k: out[k] for k in ("n_questions", "pooled", "interaction")}, indent=2))
    print(json.dumps(out["oracle"]["pooled"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
