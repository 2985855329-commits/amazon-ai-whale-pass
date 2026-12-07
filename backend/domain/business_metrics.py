"""限界上下文：业务效果指标闭环。

区别于技术六维指标（召回/MRR/忠实度），这里记录 JD 关心的业务指标：
合规通过率、文案采用率、ACoS 改善、客服首响时效、token 成本。
每次合规扫描与人工反馈都会写回，形成可度量的业务闭环。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .shared import iso


@dataclass
class BusinessEvent:
    event_id: str
    kind: str  # compliance_scan | listing_adoption | ad_optimization | feedback
    value: float
    detail: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=iso)

    def as_dict(self) -> dict:
        return {"event_id": self.event_id, "kind": self.kind,
                "value": round(self.value, 4), "detail": self.detail,
                "created_at": self.created_at}


class BusinessMetricsStore:
    """内存业务指标库：端口契约稳定，可替换为 PostgreSQL 持久化。"""

    def __init__(self) -> None:
        self._events: list[BusinessEvent] = []
        self._series: dict[str, list[float]] = defaultdict(list)

    def record(self, kind: str, value: float, detail: dict[str, Any] | None = None) -> BusinessEvent:
        event = BusinessEvent(
            f"biz-{len(self._events) + 1:06d}", kind, value, detail or {},
        )
        self._events.append(event)
        self._series[kind].append(value)
        return event

    def snapshot(self) -> dict[str, Any]:
        def avg(values: list[float]) -> float:
            return round(sum(values) / len(values), 4) if values else 0.0

        scans = self._series.get("compliance_scan", [])
        adoptions = self._series.get("listing_adoption", [])
        ads = self._series.get("ad_optimization", [])
        feedbacks = self._series.get("feedback", [])
        recent = [e.as_dict() for e in self._events[-20:]]
        return {
            "compliance_pass_rate": avg(scans),
            "listing_adoption_rate": avg(adoptions),
            "acos_improvement_pct": avg(ads),
            "feedback_adoption_rate": avg(feedbacks),
            "event_counts": {k: len(v) for k, v in self._series.items()},
            "total_events": len(self._events),
            "recent_events": recent,
        }

    def events(self, limit: int = 50) -> list[BusinessEvent]:
        return self._events[-limit:]
