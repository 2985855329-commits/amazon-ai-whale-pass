"""评估基础设施：Badcase 池、评测集与回归报告的内存仓储。"""
from __future__ import annotations

from ..domain.evaluation import (
    Badcase, BadcaseStatus, EvalReport, EvalSample, IBadcaseRepository, IEvalRepository,
)
from .knowledge_seed import EVAL_SAMPLES


class InMemoryBadcaseRepository(IBadcaseRepository):
    def __init__(self) -> None:
        self._cases: list[Badcase] = []
        self._training: list[dict] = []

    def add(self, case: Badcase) -> None:
        self._cases.append(case)

    def all(self) -> list[Badcase]:
        return list(reversed(self._cases))

    def mark(self, case_id: str, status: BadcaseStatus) -> None:
        for case in self._cases:
            if case.case_id == case_id:
                case.status = status

    def record_training(self, item: dict) -> None:
        self._training.append(item)

    def training_items(self) -> list[dict]:
        return list(self._training)


class InMemoryEvalRepository(IEvalRepository):
    def __init__(self) -> None:
        self._samples: list[EvalSample] = list(EVAL_SAMPLES)
        self._reports: list[EvalReport] = []

    def samples(self) -> list[EvalSample]:
        return list(self._samples)

    def add_sample(self, sample: EvalSample) -> None:
        if all(s.sample_id != sample.sample_id for s in self._samples):
            self._samples.append(sample)

    def save_report(self, report: EvalReport) -> None:
        self._reports.insert(0, report)
        self._reports = self._reports[:12]

    def reports(self) -> list[EvalReport]:
        return list(self._reports)
