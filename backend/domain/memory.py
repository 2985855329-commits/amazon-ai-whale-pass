"""限界上下文：Agent 记忆与状态管理。

对应 PostgreSQL（任务状态 / 审批 / 动作日志 / Outbox / 幂等）、
Redis（短期会话缓存 / AI 多级缓存）、Milvus（长期业务知识记忆）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from .shared import Confidence, iso, new_id, utcnow


@dataclass
class ChatTurn:
    query: str
    answer: str
    intent: str
    created_at: str = field(default_factory=iso)
    tokens: int = 0

    def as_dict(self) -> dict:
        return {"query": self.query, "answer": self.answer, "intent": self.intent,
                "created_at": self.created_at, "tokens": self.tokens}


@dataclass
class Session:
    session_id: str
    turns: list[ChatTurn] = field(default_factory=list)
    profile: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=iso)
    updated_at: str = field(default_factory=iso)

    def add_turn(self, turn: ChatTurn) -> None:
        self.turns.append(turn)
        self.updated_at = iso()

    def recent(self, n: int = 3) -> str:
        return "\n".join(f"用户：{t.query}\n助手：{t.answer[:80]}" for t in self.turns[-n:])

    def as_dict(self) -> dict:
        return {"session_id": self.session_id, "turn_count": len(self.turns),
                "turns": [t.as_dict() for t in self.turns[-6:]],
                "profile": self.profile, "created_at": self.created_at,
                "updated_at": self.updated_at}


@dataclass
class TaskRecord:
    task_id: str
    session_id: str
    status: str
    payload: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=iso)


@dataclass
class ActionLog:
    log_id: str
    task_id: str
    actor: str
    action: str
    detail: str
    created_at: str = field(default_factory=iso)

    @classmethod
    def create(cls, task_id: str, actor: str, action: str, detail: str) -> "ActionLog":
        return cls(new_id("log"), task_id, actor, action, detail)

    def as_dict(self) -> dict:
        return {"log_id": self.log_id, "task_id": self.task_id, "actor": self.actor,
                "action": self.action, "detail": self.detail, "created_at": self.created_at}


@dataclass
class OutboxRecord:
    event_id: str
    topic: str
    payload: dict[str, Any]
    published: bool = False
    created_at: str = field(default_factory=iso)


@dataclass
class ApprovalRecord:
    approval_id: str
    task_id: str
    subject: str
    status: str  # pending | approved | rejected
    created_at: str = field(default_factory=iso)
    payload: dict[str, Any] = field(default_factory=dict)
    decided_by: str = ""
    decided_at: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"approval_id": self.approval_id, "task_id": self.task_id,
                "subject": self.subject, "status": self.status,
                "created_at": self.created_at, "payload": self.payload,
                "decided_by": self.decided_by, "decided_at": self.decided_at,
                "note": self.note}


@dataclass
class IdempotencyRecord:
    key: str
    result: dict[str, Any]
    created_at: str = field(default_factory=iso)


@dataclass
class MemoryFact:
    """长期业务知识记忆，带置信度衰减与访问热度。"""
    fact_id: str
    content: str
    confidence: Confidence
    source: str
    hits: int = 0
    last_access: str = field(default_factory=iso)
    created_at: str = field(default_factory=iso)

    def decay(self, half_life_hours: float) -> "MemoryFact":
        hours = max(0.0, (utcnow() - _parse(self.created_at)).total_seconds() / 3600)
        self.confidence = self.confidence.decay(hours, half_life_hours)
        return self

    def as_dict(self) -> dict:
        return {"fact_id": self.fact_id, "content": self.content,
                "confidence": round(self.confidence.value, 3), "source": self.source,
                "hits": self.hits, "last_access": self.last_access}


def _parse(value: str):
    from datetime import datetime
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return utcnow()


class CacheLevel(str, Enum):
    L1_EXACT = "L1_exact"
    L2_SEMANTIC = "L2_semantic"
    L3_RESULT = "L3_result"


@runtime_checkable
class ISessionRepository(Protocol):
    def get(self, session_id: str) -> Session: ...
    def save(self, session: Session) -> None: ...
    def all(self) -> list[Session]: ...


@runtime_checkable
class IStateRepository(Protocol):
    def save_task(self, task: TaskRecord) -> None: ...
    def list_tasks(self) -> list[TaskRecord]: ...
    def add_log(self, log: ActionLog) -> None: ...
    def list_logs(self, limit: int = 50) -> list[ActionLog]: ...
    def add_outbox(self, record: OutboxRecord) -> None: ...
    def list_outbox(self) -> list[OutboxRecord]: ...
    def publish_outbox(self) -> int: ...
    def add_approval(self, record: ApprovalRecord) -> None: ...
    def list_approvals(self) -> list[ApprovalRecord]: ...
    def get_approval(self, approval_id: str) -> ApprovalRecord | None: ...
    def update_approval(self, approval_id: str, status: str,
                        decided_by: str = "", note: str = "") -> ApprovalRecord | None: ...


@runtime_checkable
class IIdempotencyStore(Protocol):
    def get(self, key: str) -> IdempotencyRecord | None: ...
    def put(self, key: str, result: dict[str, Any]) -> None: ...
    def count(self) -> int: ...


@runtime_checkable
class ILongTermMemory(Protocol):
    def add(self, fact: MemoryFact) -> None: ...
    def search(self, query: str, top_k: int = 3) -> list[MemoryFact]: ...
    def all(self) -> list[MemoryFact]: ...
    def forget(self, threshold: float) -> int: ...


@runtime_checkable
class ICacheStore(Protocol):
    def get_exact(self, key: str) -> dict[str, Any] | None: ...
    def get_semantic(self, vector: list[float], threshold: float) -> dict[str, Any] | None: ...
    def put(self, key: str, vector: list[float], value: dict[str, Any]) -> None: ...
    def stats(self) -> dict[str, Any]: ...


class ConfidenceDecayService:
    """指数半衰期置信度衰减，避免陈旧记忆污染决策。"""

    def __init__(self, half_life_hours: float) -> None:
        self.half_life_hours = half_life_hours

    def apply(self, facts: list[MemoryFact]) -> list[MemoryFact]:
        return [f.decay(self.half_life_hours) for f in facts]


class ForgettingPolicy:
    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def should_forget(self, fact: MemoryFact) -> bool:
        return fact.confidence.value < self.threshold and fact.hits < 2


class IdempotencyGuard:
    """Webhook 幂等：相同 key 直接回放首次结果。"""

    def __init__(self, store: IIdempotencyStore) -> None:
        self.store = store

    def replay(self, key: str) -> dict[str, Any] | None:
        record = self.store.get(key)
        return record.result if record else None

    def commit(self, key: str, result: dict[str, Any]) -> None:
        self.store.put(key, result)


@dataclass
class MemoryStats:
    sessions: int
    turns: int
    tasks: int
    facts: int
    outbox: int
    approvals: int
    idempotency_keys: int
    cache: dict[str, Any]

    def as_dict(self) -> dict:
        return {"sessions": self.sessions, "turns": self.turns, "tasks": self.tasks,
                "facts": self.facts, "outbox": self.outbox, "approvals": self.approvals,
                "idempotency_keys": self.idempotency_keys, "cache": self.cache}
