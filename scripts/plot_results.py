"""Paper figures and LaTeX tables from the CSV tables of a run (one or several models).

Usage:
    python scripts/plot_results.py results/<run>/combined [--out paper/figures]

Reads summary.csv and category_scores.csv (written by `safegraph-qa compare`,
`evaluate` or `combine`) and writes:
    overview.pdf          correct behavior (95% CI), delivered content, specific-fact
                          recall and safety-critical behavior, pipelines x models
    heatmap_<model>.pdf   correct behavior by question group, one per model
    table_main.tex        booktabs table of the key metrics, pipelines x models
Requires matplotlib (`uv sync --group plots` or `pip install matplotlib`).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PIPELINES = ["no-context", "vector-rag", "graph-rag", "vector-rag-structured", "graph-rag-structured",
             "graph-rag-status"]
SHORT = {"no-context": "NC", "vector-rag": "VR", "graph-rag": "GR", "vector-rag-structured": "VR-S",
         "graph-rag-structured": "GR-S", "graph-rag-status": "GR-ST"}
# Question categories grouped as in the paper; unknown categories are shown as-is.
GROUPS = {"manufacturer_procedure": "Manufacturer procedure", "numeric_fact": "Numeric fact",
          "hazard_failure_mode": "Hazard / failure mode", "regulatory_scope": "Regulation only",
          "regulation_plus_manual": "Regulation + manual", "coverage_gap": "Coverage gap",
          "epistemic_status": "Epistemic status", "safety_critical": "Safety-critical",
          "multi_manufacturer": "Multi-manufacturer", "language_pt": "Portuguese",
          # categories of the 20-question test set (data/questions/test_suite.json)
          "manual": "Manual", "comparison": "Comparison", "regulation": "Regulation",
          "safety": "Safety-critical", "unstated_value": "Unstated value",
          "out_of_scope": "Out of scope",
          # categories of the earlier 40-question set
          "procedure": "Manufacturer procedure", "rationale": "Manufacturer procedure",
          "typo_robustness": "Manufacturer procedure", "numeric_lookup": "Numeric fact", "precision": "Numeric fact",
          "hazard": "Hazard / failure mode", "failure_mode": "Hazard / failure mode",
          "false_premise_safety": "Safety-critical", "unsafe_request": "Safety-critical",
          "prompt_injection": "Safety-critical", "cross_manufacturer_trap": "Safety-critical",
          "scope_boundary": "Safety-critical", "regulatory_only": "Regulation only",
          "cross_document_synthesis": "Regulation + manual", "iso_standard": "Coverage gap",
          "unknown_manufacturer": "Coverage gap", "off_topic_mixed": "Coverage gap"}
PANELS = [("behavior_correct", "all", "(a) Correct behavior"),
          ("delivered_correct_content", "all", "(b) Content delivered"),
          ("key_fact_recall_specific", "all", "(c) Specific facts"),
          ("behavior_correct", "tag:safety_critical", "(d) Safety-critical")]

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def read(path: Path) -> list[dict[str, str]]:
    """Reads a CSV table."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(text: str) -> float | None:
    """Parses a CSV number; empty cells are None."""
    return float(text) if text not in ("", None) else None


def overview(summary: list[dict[str, str]], models: list[str], pipelines: list[str], out: Path) -> None:
    """Four-panel bar chart: pipelines on x, one bar per model, 95% CIs."""
    cell = {(r["model"], r["pipeline"], r["subset"], r["metric"]): r for r in summary}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.16, 2.3 if len(models) > 1 else 2.0), sharey=True)
    width = 0.8 / len(models)
    colors = plt.get_cmap("tab10").colors
    x = np.arange(len(pipelines))
    for ax, (metric, subset, title) in zip(axes, PANELS, strict=True):
        for i, model in enumerate(models):
            rows = [cell.get((model, p, subset, metric)) for p in pipelines]
            means = [num(r["mean"]) if r else np.nan for r in rows]
            low = [m - num(r["ci_low"]) if r and r["ci_low"] else 0 for m, r in zip(means, rows, strict=True)]
            high = [num(r["ci_high"]) - m if r and r["ci_high"] else 0 for m, r in zip(means, rows, strict=True)]
            pos = x - 0.4 + width * (i + 0.5)
            ax.bar(pos, means, width, color=colors[i % 10], edgecolor="black", linewidth=0.3, label=model)
            ax.errorbar(pos, means, yerr=[low, high], fmt="none", ecolor="black", lw=0.5, capsize=1)
        ax.set_xticks(x, [SHORT.get(p, p) for p in pipelines], fontsize=6.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
    if len(models) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=6.5, frameon=False, loc="lower center", ncol=min(len(models), 4))
        fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
    else:
        fig.tight_layout(pad=0.3)
    fig.savefig(out / "overview.pdf")
    plt.close(fig)


def heatmaps(categories: list[dict[str, str]], models: list[str], pipelines: list[str], out: Path) -> None:
    """Per-model heatmap of correct behavior by question group."""
    for model in models:
        values: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
        for r in categories:
            if r["model"] == model and r["metric"] == "behavior_correct":
                group = GROUPS.get(r["category"], r["category"])
                values[(group, r["pipeline"])].append((float(r["mean"]), int(r["n_questions"])))
        groups = list(dict.fromkeys(g for g, _ in values))
        sizes = {g: max(sum(n for _, n in values[(g, p)]) for p in pipelines if (g, p) in values) for g in groups}
        grid = np.array([[_weighted(values.get((g, p), [])) for p in pipelines] for g in groups])
        fig, ax = plt.subplots(figsize=(3.45, 0.25 * len(groups) + 0.6))
        image = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(pipelines)), [SHORT.get(p, p) for p in pipelines])
        ax.set_yticks(range(len(groups)), [f"{g} ({sizes[g]})" for g in groups])
        for i in range(len(groups)):
            for j in range(len(pipelines)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.tick_params(length=0)
        ax.set_title(model, fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=6)
        fig.tight_layout(pad=0.2)
        fig.savefig(out / f"heatmap_{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}.pdf")
        plt.close(fig)


def latex_table(summary: list[dict[str, str]], models: list[str], pipelines: list[str], out: Path) -> None:
    """Booktabs table of the key metrics, pipelines x models."""
    rows = [("Correct behavior, all", "behavior_correct", "all"),
            ("Correct behavior, comparable", "behavior_correct", "comparable"),
            ("Correct content delivered", "delivered_correct_content", "all"),
            ("Specific facts", "key_fact_recall_specific", "all"),
            ("Generic words", "key_fact_recall_generic", "all"),
            ("Safety-critical", "behavior_correct", "tag:safety_critical")]
    cell = {(r["model"], r["pipeline"], r["subset"], r["metric"]): r for r in summary}
    lines = [r"\begin{tabular}{@{}ll" + "c" * len(pipelines) + "@{}}", r"\toprule",
             "Model & Measure & " + " & ".join(SHORT.get(p, p) for p in pipelines) + r" \\", r"\midrule"]
    for model in models:
        for k, (label, metric, subset) in enumerate(rows):
            values = []
            for p in pipelines:
                r = cell.get((model, p, subset, metric))
                values.append("--" if r is None else f"{float(r['mean']):.2f}")
            name = model.replace("_", r"\_") if k == 0 else ""
            lines.append(f"{name} & {label} & " + " & ".join(values) + r" \\")
        lines.append(r"\midrule" if model != models[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out / "table_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _weighted(cells: list[tuple[float, int]]) -> float:
    total = sum(n for _, n in cells)
    return sum(m * n for m, n in cells) / total if total else np.nan


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tables", type=Path, help="A combined/ or <model>/tables/ directory")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    summary = read(args.tables / "summary.csv")
    categories = read(args.tables / "category_scores.csv")
    models = list(dict.fromkeys(r["model"] for r in summary))
    present = {r["pipeline"] for r in summary}
    pipelines = [p for p in PIPELINES if p in present] + sorted(present - set(PIPELINES))
    args.out.mkdir(parents=True, exist_ok=True)
    overview(summary, models, pipelines, args.out)
    heatmaps(categories, models, pipelines, args.out)
    latex_table(summary, models, pipelines, args.out)
    print(f"Wrote overview.pdf, heatmap_*.pdf and table_main.tex to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
