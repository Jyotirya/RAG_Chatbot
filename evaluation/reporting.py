"""Reporting utilities for experiment results."""

from __future__ import annotations

from pathlib import Path
from typing import List

from .experiment_runner import ExperimentResult



def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)



def build_metrics_table(results: List[ExperimentResult]) -> str:
    headers = [
        "experiment_name",
        "precision_at_5",
        "recall_at_5",
        "hit_rate",
        "mrr",
        "avg_grounding_score",
        "avg_keyword_overlap",
        "average_answer_score",
    ]

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in results:
        row = [
            r.experiment_name,
            _fmt(r.precision_at_5),
            _fmt(r.recall_at_5),
            _fmt(r.hit_rate),
            _fmt(r.mrr),
            _fmt(r.avg_grounding_score),
            _fmt(r.avg_keyword_overlap),
            _fmt(r.average_answer_score),
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)



def build_comparison_summary(results: List[ExperimentResult]) -> str:
    if not results:
        return "No experiment results."

    best_mrr = max(results, key=lambda r: r.mrr)
    best_recall = max(results, key=lambda r: r.recall_at_5)
    best_precision = max(results, key=lambda r: r.precision_at_5)

    lines = [
        "# Experiment Comparison Summary",
        "",
        f"- Best MRR: **{best_mrr.experiment_name}** ({best_mrr.mrr:.4f})",
        f"- Best Recall@5: **{best_recall.experiment_name}** ({best_recall.recall_at_5:.4f})",
        f"- Best Precision@5: **{best_precision.experiment_name}** ({best_precision.precision_at_5:.4f})",
        "",
        "## Metrics Table",
        "",
        build_metrics_table(results),
    ]
    return "\n".join(lines)



def write_reports(results: List[ExperimentResult], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    table = build_metrics_table(results)
    summary = build_comparison_summary(results)

    (output_dir / "metrics_table.md").write_text(table + "\n", encoding="utf-8")
    (output_dir / "comparison_summary.md").write_text(summary + "\n", encoding="utf-8")
