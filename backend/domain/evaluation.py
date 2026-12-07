"""限界上下文：Badcase 回流与全链路 AI 评估闭环。

覆盖 Recall@K、MRR、Answer Relevance、Faithfulness、Noise Rate、Latency，
以及大模型 Judge 自动评测与 CI/CD 回归门禁。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from .shared import iso, jaccard, new_id


class FeedbackType(str, Enum):
    NEGATIVE = "negative"
    CORRECTION = "correction"
    HUMAN_FIX = "human_fix"


class BadcaseStatus(str, Enum):
    PENDING = "pending"
    LABELED = "labeled"
    TRAINED = "trained"


@dataclass
class Badcase:
    case_id: str
    session_id: str
    query: str
    answer: str
    feedback_type: FeedbackType
    expected_answer: str = ""
    expected_doc_ids: list[str] = field(default_factory=list)
    intent_hint: str = ""
    status: BadcaseStatus = BadcaseStatus.PENDING
    created_at: str = field(default_factory=iso)

    @classmethod
    def create(cls, session_id: str, query: str, answer: str,
               feedback_type: FeedbackType, **kwargs: Any) -> "Badcase":
        return cls(new_id("bad"), session_id, query, answer, feedback_type, **kwargs)

    def as_dict(self) -> dict:
        return {"case_id": self.case_id, "session_id": self.session_id,
                "query": self.query, "answer": self.answer[:120],
                "feedback_type": self.feedback_type.value,
                "expected_answer": self.expected_answer,
                "expected_doc_ids": self.expected_doc_ids,
                "intent_hint": self.intent_hint, "status": self.status.value,
                "created_at": self.created_at}


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    query: str
    intent: str
    expected_doc_ids: tuple[str, ...]
    keywords: tuple[str, ...]


@dataclass
class JudgeVerdict:
    score: float
    verdict: str
    reasons: list[str]

    def as_dict(self) -> dict:
        return {"score": round(self.score, 3), "verdict": self.verdict,
                "reasons": self.reasons}


@dataclass
class EvalCaseResult:
    sample_id: str
    query: str
    recall_at_k: float
    reciprocal_rank: float
    answer_relevance: float
    faithfulness: float
    noise_rate: float
    latency_ms: float
    judge_score: float
    passed: bool

    def as_dict(self) -> dict:
        return {"sample_id": self.sample_id, "query": self.query,
                "recall_at_k": round(self.recall_at_k, 3),
                "reciprocal_rank": round(self.reciprocal_rank, 3),
                "answer_relevance": round(self.answer_relevance, 3),
                "faithfulness": round(self.faithfulness, 3),
                "noise_rate": round(self.noise_rate, 3),
                "latency_ms": round(self.latency_ms, 1),
                "judge_score": round(self.judge_score, 3), "passed": self.passed}


@dataclass
class EvalReport:
    report_id: str
    created_at: str
    cases: list[EvalCaseResult]
    aggregates: dict[str, float]
    passed: bool
    baseline_delta: dict[str, float]
    thresholds: dict[str, float]

    def as_dict(self) -> dict:
        return {"report_id": self.report_id, "created_at": self.created_at,
                "case_count": len(self.cases),
                "cases": [c.as_dict() for c in self.cases],
                "aggregates": {k: round(v, 3) for k, v in self.aggregates.items()},
                "passed": self.passed,
                "baseline_delta": {k: round(v, 3) for k, v in self.baseline_delta.items()},
                "thresholds": self.thresholds}


@runtime_checkable
class IBadcaseRepository(Protocol):
    def add(self, case: Badcase) -> None: ...
    def all(self) -> list[Badcase]: ...
    def mark(self, case_id: str, status: BadcaseStatus) -> None: ...
    def training_items(self) -> list[dict[str, Any]]: ...


@runtime_checkable
class IEvalRepository(Protocol):
    def samples(self) -> list[EvalSample]: ...
    def add_sample(self, sample: EvalSample) -> None: ...
    def save_report(self, report: EvalReport) -> None: ...
    def reports(self) -> list[EvalReport]: ...


def _tokens(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" else " "
                      for ch in text)
    grams = {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}
    return {g.strip() for g in grams if g.strip()}


class RetrievalMetrics:
    @staticmethod
    def recall_at_k(retrieved: list[str], relevant: list[str], k: int = 5) -> float:
        if not relevant:
            return 1.0
        hit = len(set(retrieved[:k]) & set(relevant))
        return min(1.0, hit / len(relevant))

    @staticmethod
    def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant:
                return 1.0 / (i + 1)
        return 0.0

    @staticmethod
    def mrr(ranks: list[float]) -> float:
        return sum(ranks) / len(ranks) if ranks else 0.0


class AnswerMetrics:
    @staticmethod
    def relevance(answer: str, keywords: tuple[str, ...]) -> float:
        if not keywords:
            return 0.5
        return sum(1 for kw in keywords if kw in answer) / len(keywords)

    @staticmethod
    def faithfulness(answer: str, evidence: list[str]) -> float:
        """声明级 Faithfulness：仅对含数值 / 规范 / 引用的事实句计算证据覆盖率。

        推理性建议句不参与打分，带 `[n]` 引用的句子视为强依据，抑制无依据生成。
        """
        e_tokens: set[str] = set()
        for text in evidence:
            e_tokens |= _tokens(text)
        if not e_tokens:
            return 0.0
        sentences = [s.strip() for s in re.split(r"[\n。；]", answer) if len(s.strip()) >= 10]
        claims = [s for s in sentences
                  if re.search(r"\d|\[\d+\]|必须|不超过|超过|低于|SLA|口径|阈值|禁止", s)]
        if not claims:
            claims = sentences[:5]
        scores = []
        for sentence in claims:
            tokens = _tokens(sentence)
            coverage = len(tokens & e_tokens) / len(tokens) if tokens else 0.0
            if re.search(r"\[\d+\]", sentence):
                coverage = max(coverage, 0.92)
            scores.append(min(1.0, coverage))
        return sum(scores) / len(scores) if scores else 0.0

    @staticmethod
    def noise_rate(context_ids: list[str], relevant_ids: list[str]) -> float:
        if not context_ids:
            return 1.0
        noise = sum(1 for d in context_ids if d not in set(relevant_ids))
        return noise / len(context_ids)


class LLMJudge:
    """大模型 Judge 自动评测（本地可运行代理实现，可替换为 Qwen3-Judge）。"""

    def evaluate(self, answer: str, evidence: list[str], relevance: float,
                 faithfulness: float) -> JudgeVerdict:
        reasons: list[str] = []
        score = 0.45 * relevance + 0.45 * faithfulness
        if len(answer) >= 80:
            score += 0.05
            reasons.append("答案结构完整，覆盖操作建议")
        else:
            reasons.append("答案偏短，建议补充处置步骤")
        if evidence:
            score += 0.05
            reasons.append("结论附可追溯证据")
        else:
            reasons.append("缺少证据引用，存在幻觉风险")
        if faithfulness < 0.4:
            reasons.append("Faithfulness 偏低，需检查检索正负例")
        score = max(0.0, min(1.0, score))
        verdict = "pass" if score >= 0.65 else "needs_review"
        return JudgeVerdict(score, verdict, reasons)


class FeedbackLoopService:
    """负反馈 / 纠偏 / 人工修正 → 训练集与评测集，同时沉淀检索正负例。"""

    LABELS = {
        FeedbackType.NEGATIVE: "用户负反馈",
        FeedbackType.CORRECTION: "用户纠偏记录",
        FeedbackType.HUMAN_FIX: "人工修正标注",
    }

    def triage(self, case: Badcase) -> dict[str, Any]:
        training = {
            "instruction": case.query,
            "input": case.intent_hint,
            "output": case.expected_answer or "（待人工标注标准答案）",
            "source": self.LABELS[case.feedback_type],
            "lora_target": "qwen3-32b-lora-adapter",
        }
        eval_item = {
            "sample_id": f"eval_{case.case_id}",
            "query": case.query,
            "intent": case.intent_hint,
            "expected_doc_ids": case.expected_doc_ids,
            "keywords": [w for w in case.expected_answer.split() if w][:4],
        }
        positives = case.expected_doc_ids
        return {"training_item": training, "eval_item": eval_item,
                "positive_doc_ids": positives,
                "negative_doc_ids": [], "status": BadcaseStatus.LABELED.value}


class RegressionService:
    """CI/CD 回归门禁：聚合多维指标并与基线对比。"""

    def __init__(self, thresholds: dict[str, float]) -> None:
        self.thresholds = thresholds

    def summarize(self, cases: list[EvalCaseResult],
                  baseline: dict[str, float] | None = None) -> EvalReport:
        def avg(key: str) -> float:
            return sum(getattr(c, key) for c in cases) / len(cases) if cases else 0.0

        latencies = sorted(c.latency_ms for c in cases)
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0
        aggregates = {
            "recall_at_k": avg("recall_at_k"),
            "mrr": RetrievalMetrics.mrr([c.reciprocal_rank for c in cases]),
            "answer_relevance": avg("answer_relevance"),
            "faithfulness": avg("faithfulness"),
            "noise_rate": avg("noise_rate"),
            "latency_p95_ms": p95,
            "judge_score": avg("judge_score"),
            "pass_rate": sum(1 for c in cases if c.passed) / len(cases) if cases else 0.0,
        }
        baseline = baseline or {
            "recall_at_k": 0.66, "mrr": 0.56, "faithfulness": 0.64,
            "answer_relevance": 0.61, "noise_rate": 0.40, "latency_p95_ms": 3100.0,
        }
        delta = {k: round(aggregates.get(k, 0.0) - v, 3) for k, v in baseline.items()}
        passed = (
            aggregates["recall_at_k"] >= self.thresholds["recall_at_k"]
            and aggregates["mrr"] >= self.thresholds["mrr"]
            and aggregates["faithfulness"] >= self.thresholds["faithfulness"]
            and aggregates["answer_relevance"] >= self.thresholds["answer_relevance"]
            and aggregates["noise_rate"] <= self.thresholds["noise_rate"]
            and aggregates["latency_p95_ms"] <= self.thresholds["latency_p95_ms"]
        )
        return EvalReport(new_id("report"), iso(), cases, aggregates, passed, delta,
                          dict(self.thresholds))
