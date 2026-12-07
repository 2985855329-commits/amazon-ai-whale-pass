"""可重复运行的检索评测：Recall@K / MRR / Faithfulness 持久化报告。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..domain.evaluation import AnswerMetrics, RetrievalMetrics
from ..domain.intent import IntentType
from .llm import GenerationRequest


@dataclass(frozen=True)
class RetrievalEvalCase:
    case_id: str
    query: str
    intent: str
    expected_doc_ids: tuple[str, ...]


class RetrievalEvaluator:
    def __init__(self, pipeline: Any, classifier: Any, policy: Any, llm: Any,
                 cases_path: str, report_path: str) -> None:
        self.pipeline = pipeline
        self.classifier = classifier
        self.policy = policy
        self.llm = llm
        self.cases_path = Path(cases_path)
        self.report_path = Path(report_path)

    def load_cases(self) -> list[RetrievalEvalCase]:
        data = json.loads(self.cases_path.read_text(encoding="utf-8"))
        return [
            RetrievalEvalCase(
                item["case_id"], item["query"], item["intent"],
                tuple(item.get("expected_doc_ids", [])),
            )
            for item in data.get("cases", [])
        ]

    def run(self, k: int = 5) -> dict[str, Any]:
        cases = self.load_cases()
        results: list[dict[str, Any]] = []
        for case in cases:
            prediction = self.classifier.classify(case.query, "")
            route = self.policy.decide(prediction)
            retrieval = self.pipeline.retrieve(case.query, route)
            retrieved = [d.doc.doc_id for d in retrieval.context]
            expected = list(case.expected_doc_ids)
            relevant_texts = [d.doc.content for d in retrieval.context]
            gen = self.llm.generate(GenerationRequest(
                query=case.query, intents=(IntentType(case.intent),),
                evidence=retrieval.context, strategy=route.strategy,
            ))
            faithfulness = AnswerMetrics.faithfulness(gen.answer, relevant_texts)
            recall = RetrievalMetrics.recall_at_k(retrieved, expected, k=k)
            rr = RetrievalMetrics.reciprocal_rank(retrieved, expected)
            results.append({
                "case_id": case.case_id, "query": case.query, "intent": case.intent,
                "expected": expected, "retrieved": retrieved[:k],
                "recall_at_k": round(recall, 4), "mrr": round(rr, 4),
                "faithfulness": round(faithfulness, 4),
                "detected_intent": prediction.primary.intent.value,
                "route": route.strategy,
            })

        aggregates = {
            "case_count": len(results),
            "recall_at_k": round(sum(r["recall_at_k"] for r in results) / max(1, len(results)), 4),
            "mrr": round(sum(r["mrr"] for r in results) / max(1, len(results)), 4),
            "faithfulness": round(sum(r["faithfulness"] for r in results) / max(1, len(results)), 4),
        }
        report = {"k": k, "aggregates": aggregates, "cases": results}
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report
