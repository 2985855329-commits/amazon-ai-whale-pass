"""应用层 DTO：接口层与用例之间的数据契约（保持纯数据、可 JSON 序列化）。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ChatCommand:
    query: str
    session_id: str = ""
    idempotency_key: str = ""
    use_cache: bool = True
    tenant_id: str = ""


@dataclass
class ListingGenerateCommand:
    query: str
    session_id: str = ""
    product_hint: str = ""
    tone: str = "professional"
    target_audience: str = ""
    auto_approve: bool = False
    tenant_id: str = ""


@dataclass
class ApprovalDecideCommand:
    approval_id: str
    approved: bool
    decided_by: str = "human"
    note: str = ""
    tenant_id: str = ""


@dataclass
class FeedbackCommand:
    session_id: str
    query: str
    answer: str
    feedback_type: str = "negative"
    expected_answer: str = ""
    expected_doc_ids: list[str] = field(default_factory=list)
    negative_doc_ids: list[str] = field(default_factory=list)
    intent_hint: str = ""


@dataclass
class ChatResult:
    request_id: str
    session_id: str
    trace_id: str
    answer: str
    blocked: bool = False
    intent: dict[str, Any] = field(default_factory=dict)
    distribution: list[dict[str, Any]] = field(default_factory=list)
    route: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] = field(default_factory=dict)
    agents: dict[str, Any] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    guardrail: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    approval: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens: int = 0
    model: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
