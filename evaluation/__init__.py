"""RAG evaluation framework package."""

from .dataset import EvalDataset, EvalQuery, load_eval_dataset
from .experiment_runner import ExperimentConfig, ExperimentRunner, ExperimentResult
from .generation_eval import evaluate_generation
from .reporting import build_comparison_summary, build_metrics_table, write_reports
from .retrieval_eval import evaluate_retrieval

__all__ = [
    "EvalDataset",
    "EvalQuery",
    "load_eval_dataset",
    "ExperimentConfig",
    "ExperimentRunner",
    "ExperimentResult",
    "evaluate_retrieval",
    "evaluate_generation",
    "build_metrics_table",
    "build_comparison_summary",
    "write_reports",
]
