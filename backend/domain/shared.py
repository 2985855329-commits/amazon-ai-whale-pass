"""领域层共享内核：通用值对象与工具函数。"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None = None) -> str:
    return (dt or utcnow()).isoformat(timespec="seconds")


def new_id(prefix: str = "id") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def token_estimate(text: str) -> int:
    """中文按字、英文按 ~4 字符折算的轻量 token 估算。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(1, cjk + (len(text) - cjk) // 4)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class Confidence:
    """置信度值对象，支持按时间指数衰减（记忆遗忘 / 意图时效）。"""
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", clamp(float(self.value)))

    def decay(self, elapsed_hours: float, half_life_hours: float = 72.0) -> "Confidence":
        if half_life_hours <= 0 or elapsed_hours <= 0:
            return self
        return Confidence(self.value * (0.5 ** (elapsed_hours / half_life_hours)))

    def above(self, threshold: float) -> bool:
        return self.value >= threshold

    @property
    def level(self) -> str:
        if self.value >= 0.75:
            return "high"
        if self.value >= 0.45:
            return "medium"
        return "low"


class DomainError(Exception):
    """领域异常基类。"""


class GuardrailBlocked(DomainError):
    """安全护栏拦截。"""

    def __init__(self, rules: list[str], text: str) -> None:
        super().__init__("安全护栏拦截：" + "、".join(rules))
        self.rules = rules
        self.text = text


@dataclass
class DomainEvent:
    """轻量领域事件，用于 Outbox 模式。"""
    event_id: str
    topic: str
    payload: dict[str, Any]
    created_at: str

    @classmethod
    def create(cls, topic: str, payload: dict[str, Any]) -> "DomainEvent":
        return cls(new_id("evt"), topic, payload, iso())
