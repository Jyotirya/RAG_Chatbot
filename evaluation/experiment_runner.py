"""Experiment runner for RAG evaluation and benchmarking."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .dataset import EvalDataset, EvalQuery
from .generation_eval import GenerationEvalResult, LLMScoreFn, evaluate_generation
from .metrics import mean
from .retrieval_eval import RetrievalEvalResult, evaluate_retrieval


RunPipelineFn = Callable[[str], Dict[str, Any]]
PipelineFactoryFn = Callable[[Dict[str, Any]], RunPipelineFn]


@dataclass
class ExperimentConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryEvaluationRecord:
    query: str
    retrieval: RetrievalEvalResult
    generation: GenerationEvalResult
    pipeline_output: Dict[str, Any]


@dataclass
class ExperimentResult:
    experiment_name: str
    params: Dict[str, Any]
    precision_at_5: float
    recall_at_5: float
    hit_rate: float
    mrr: float
    avg_grounding_score: float
    avg_keyword_overlap: float
    average_answer_score: Optional[float]
    per_query: List[QueryEvaluationRecord]


class ExperimentRunner:
    """Run multiple experiments against the same evaluation dataset."""

    def __init__(
        self,
        dataset: EvalDataset,
        pipeline_factory: PipelineFactoryFn,
        output_dir: str | Path = "evaluation_results",
    ) -> None:
        self.dataset = dataset
        self.pipeline_factory = pipeline_factory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_experiment(
        self,
        config: ExperimentConfig,
        k: int = 5,
        llm_scorer: Optional[LLMScoreFn] = None,
    ) -> ExperimentResult:
        run_pipeline = self.pipeline_factory(config.params)

        per_query: List[QueryEvaluationRecord] = []
        for sample in self.dataset.samples:
            output = run_pipeline(sample.query)
            retrieval = evaluate_retrieval(sample=sample, pipeline_output=output, k=k)
            generation = evaluate_generation(
                query=sample.query,
                pipeline_output=output,
                expected_keywords=sample.expected_keywords,
                llm_scorer=llm_scorer,
            )

            per_query.append(
                QueryEvaluationRecord(
                    query=sample.query,
                    retrieval=retrieval,
                    generation=generation,
                    pipeline_output=output,
                )
            )

        llm_scores = [r.generation.llm_score for r in per_query if r.generation.llm_score is not None]

        result = ExperimentResult(
            experiment_name=config.name,
            params=config.params,
            precision_at_5=mean(r.retrieval.precision_at_k for r in per_query),
            recall_at_5=mean(r.retrieval.recall_at_k for r in per_query),
            hit_rate=mean(r.retrieval.hit_rate for r in per_query),
            mrr=mean(r.retrieval.reciprocal_rank for r in per_query),
            avg_grounding_score=mean(r.generation.grounding_score for r in per_query),
            avg_keyword_overlap=mean(r.generation.keyword_overlap_score for r in per_query),
            average_answer_score=mean(llm_scores) if llm_scores else None,
            per_query=per_query,
        )

        self._persist_single_result(result)
        return result

    def run_many(
        self,
        configs: List[ExperimentConfig],
        k: int = 5,
        llm_scorer: Optional[LLMScoreFn] = None,
    ) -> List[ExperimentResult]:
        results = [self.run_experiment(cfg, k=k, llm_scorer=llm_scorer) for cfg in configs]
        self._persist_summary(results)
        return results

    def _persist_single_result(self, result: ExperimentResult) -> None:
        exp_dir = self.output_dir / result.experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "experiment_name": result.experiment_name,
            "params": result.params,
            "precision_at_5": result.precision_at_5,
            "recall_at_5": result.recall_at_5,
            "hit_rate": result.hit_rate,
            "mrr": result.mrr,
            "avg_grounding_score": result.avg_grounding_score,
            "avg_keyword_overlap": result.avg_keyword_overlap,
            "average_answer_score": result.average_answer_score,
            "per_query": [
                {
                    "query": q.query,
                    "retrieval": asdict(q.retrieval),
                    "generation": asdict(q.generation),
                    "pipeline_output": q.pipeline_output,
                }
                for q in result.per_query
            ],
        }

        (exp_dir / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _persist_summary(self, results: List[ExperimentResult]) -> None:
        payload = [
            {
                "experiment_name": r.experiment_name,
                "params": r.params,
                "precision_at_5": r.precision_at_5,
                "recall_at_5": r.recall_at_5,
                "hit_rate": r.hit_rate,
                "mrr": r.mrr,
                "avg_grounding_score": r.avg_grounding_score,
                "avg_keyword_overlap": r.avg_keyword_overlap,
                "average_answer_score": r.average_answer_score,
            }
            for r in results
        ]

        (self.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
