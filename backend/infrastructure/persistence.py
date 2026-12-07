"""持久化适配器：PostgreSQL / Redis / Milvus 的进程内代理实现。

承载 Session、TaskState、ActionLog、Outbox、Approval、幂等键与 AI 多级缓存；
替换真实中间件时仅需实现 domain/memory.py 中的端口协议。
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..domain.memory import (
    ActionLog, ApprovalRecord, ICacheStore, IIdempotencyStore, ILongTermMemory,
    ISessionRepository, IStateRepository, IdempotencyRecord, MemoryFact, OutboxRecord,
    Session, TaskRecord,
)
from ..domain.shared import iso, jaccard
from .retrieval import lex_tokens


class InMemorySessionRepository(ISessionRepository):
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = OrderedDict()

    def get(self, session_id: str) -> Session:
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id)
        return self._sessions[session_id]

    def save(self, session: Session) -> None:
        self._sessions[session.session_id] = session

    def all(self) -> list[Session]:
        return list(self._sessions.values())


class InMemoryStateRepository(IStateRepository):
    def __init__(self) -> None:
        self.tasks: dict[str, TaskRecord] = {}
        self.logs: list[ActionLog] = []
        self.outbox: list[OutboxRecord] = []
        self.approvals: list[ApprovalRecord] = []

    def save_task(self, task: TaskRecord) -> None:
        self.tasks[task.task_id] = task

    def list_tasks(self) -> list[TaskRecord]:
        return list(self.tasks.values())

    def add_log(self, log: ActionLog) -> None:
        self.logs.append(log)

    def list_logs(self, limit: int = 50) -> list[ActionLog]:
        return list(reversed(self.logs))[:limit]

    def add_outbox(self, record: OutboxRecord) -> None:
        self.outbox.append(record)

    def list_outbox(self) -> list[OutboxRecord]:
        return list(self.outbox)

    def publish_outbox(self) -> int:
        count = 0
        for record in self.outbox:
            if not record.published:
                record.published = True
                count += 1
        return count

    def add_approval(self, record: ApprovalRecord) -> None:
        self.approvals.append(record)

    def list_approvals(self) -> list[ApprovalRecord]:
        return list(self.approvals)

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        return next((a for a in self.approvals if a.approval_id == approval_id), None)

    def update_approval(self, approval_id: str, status: str,
                        decided_by: str = "", note: str = "") -> ApprovalRecord | None:
        record = self.get_approval(approval_id)
        if record is None:
            return None
        record.status = status
        record.decided_by = decided_by
        record.decided_at = iso()
        record.note = note
        return record


class InMemoryIdempotencyStore(IIdempotencyStore):
    def __init__(self) -> None:
        self._records: dict[str, IdempotencyRecord] = {}

    def get(self, key: str) -> IdempotencyRecord | None:
        return self._records.get(key)

    def put(self, key: str, result: dict) -> None:
        self._records[key] = IdempotencyRecord(key, result)

    def count(self) -> int:
        return len(self._records)


class InMemoryLongTermMemory(ILongTermMemory):
    """Milvus 长期记忆代理：置信度衰减 + 遗忘淘汰 + 词项相似检索。"""

    def __init__(self, forget_threshold: float = 0.18) -> None:
        self._facts: dict[str, MemoryFact] = {}
        self._forget_threshold = forget_threshold
        self.forgotten = 0

    def add(self, fact: MemoryFact) -> None:
        existing = self._facts.get(fact.fact_id)
        if existing:
            existing.hits += 1
            existing.last_access = iso()
            return
        self._facts[fact.fact_id] = fact

    def search(self, query: str, top_k: int = 3) -> list[MemoryFact]:
        q = set(lex_tokens(query))
        ranked = sorted(
            self._facts.values(),
            key=lambda f: (-jaccard(q, set(lex_tokens(f.content))), -f.confidence.value),
        )
        return ranked[:top_k]

    def all(self) -> list[MemoryFact]:
        return list(self._facts.values())

    def forget(self, threshold: float | None = None) -> int:
        limit = threshold if threshold is not None else self._forget_threshold
        doomed = [f.fact_id for f in self._facts.values()
                  if f.confidence.value < limit and f.hits < 2]
        for fact_id in doomed:
            del self._facts[fact_id]
        self.forgotten += len(doomed)
        return len(doomed)

    def decay_all(self, half_life_hours: float) -> None:
        for fact in self._facts.values():
            fact.decay(half_life_hours)

    def bump(self, fact: MemoryFact) -> None:
        """写入后替换实体，保持 dataclass 引用一致。"""
        self._facts[fact.fact_id] = replace(fact)


class InMemoryAICache(ICacheStore):
    """Redis AI 多级缓存：L1 精确 LRU / L2 语义向量 / L3 结果 TTL。"""

    def __init__(self, capacity: int = 64, ttl_seconds: int = 1800) -> None:
        self._l1: OrderedDict[str, dict] = OrderedDict()
        self._l2: list[tuple[list[float], dict]] = []
        self._l3: dict[str, tuple[dict, float]] = {}
        self._capacity = capacity
        self._ttl = ttl_seconds
        self.hits = {"L1_exact": 0, "L2_semantic": 0, "L3_result": 0}
        self.misses = 0
        self.level = ""
        self.provider = "memory"

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def get_exact(self, key: str) -> dict | None:
        if key in self._l1:
            self._l1.move_to_end(key)
            self.hits["L1_exact"] += 1
            self.level = "L1_exact"
            return self._l1[key]
        entry = self._l3.get(key)
        if entry and entry[1] > time.time():
            self.hits["L3_result"] += 1
            self.level = "L3_result"
            return entry[0]
        if entry:
            del self._l3[key]
        self.misses += 1
        return None

    def get_semantic(self, vector: list[float], threshold: float) -> dict | None:
        best, best_score = None, 0.0
        for vec, value in self._l2:
            score = self._cosine(vec, vector)
            if score > best_score:
                best, best_score = value, score
        if best is not None and best_score >= threshold:
            self.hits["L2_semantic"] += 1
            self.level = "L2_semantic"
            return best
        return None

    def put(self, key: str, vector: list[float], value: dict) -> None:
        self._l1[key] = value
        self._l1.move_to_end(key)
        while len(self._l1) > self._capacity:
            self._l1.popitem(last=False)
        self._l2.append((vector, value))
        self._l2 = self._l2[-self._capacity:]
        self._l3[key] = (value, time.time() + self._ttl)

    def stats(self) -> dict:
        return {"size_l1": len(self._l1), "size_l2": len(self._l2),
                "size_l3": len(self._l3), "hits": dict(self.hits),
                "misses": self.misses, "last_level": self.level,
                "hit_rate": round(sum(self.hits.values())
                                  / max(1, sum(self.hits.values()) + self.misses), 3)}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class SQLiteStateRepository(IStateRepository):
    """SQLite 状态仓库：LangGraph 检查点与业务状态共用同一数据库文件。

    进程重启后任务、日志、Outbox 与审批记录仍可恢复；后续替换为 PostgreSQL
    只需实现 domain/memory.py 中相同的 IStateRepository 端口。
    """

    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY, session_id TEXT, status TEXT,
                    payload TEXT, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS action_logs (
                    log_id TEXT PRIMARY KEY, task_id TEXT, actor TEXT, action TEXT,
                    detail TEXT, created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS outbox (
                    event_id TEXT PRIMARY KEY, topic TEXT, payload TEXT,
                    published INTEGER DEFAULT 0, created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY, task_id TEXT, subject TEXT,
                    status TEXT, created_at TEXT, payload TEXT,
                    decided_by TEXT, decided_at TEXT, note TEXT
                );
            """)
            self._conn.commit()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor

    @staticmethod
    def _task_from(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(row["task_id"], row["session_id"], row["status"],
                          json.loads(row["payload"] or "{}"), row["updated_at"])

    @staticmethod
    def _approval_from(row: sqlite3.Row) -> ApprovalRecord:
        return ApprovalRecord(
            row["approval_id"], row["task_id"], row["subject"], row["status"],
            row["created_at"], json.loads(row["payload"] or "{}"),
            row["decided_by"] or "", row["decided_at"] or "", row["note"] or "",
        )

    def save_task(self, task: TaskRecord) -> None:
        self._execute(
            "INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?)",
            (task.task_id, task.session_id, task.status, _json(task.payload), task.updated_at),
        )

    def list_tasks(self) -> list[TaskRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM tasks").fetchall()
        return [self._task_from(r) for r in rows]

    def add_log(self, log: ActionLog) -> None:
        self._execute(
            "INSERT OR REPLACE INTO action_logs VALUES (?,?,?,?,?,?)",
            (log.log_id, log.task_id, log.actor, log.action, log.detail, log.created_at),
        )

    def list_logs(self, limit: int = 50) -> list[ActionLog]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM action_logs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [ActionLog(r["log_id"], r["task_id"], r["actor"], r["action"],
                          r["detail"], r["created_at"]) for r in rows]

    def add_outbox(self, record: OutboxRecord) -> None:
        self._execute(
            "INSERT OR REPLACE INTO outbox VALUES (?,?,?,?,?)",
            (record.event_id, record.topic, _json(record.payload),
             int(record.published), record.created_at),
        )

    def list_outbox(self) -> list[OutboxRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM outbox").fetchall()
        return [OutboxRecord(r["event_id"], r["topic"], json.loads(r["payload"] or "{}"),
                             bool(r["published"]), r["created_at"]) for r in rows]

    def publish_outbox(self) -> int:
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE outbox SET published = 1 WHERE published = 0"
            )
            self._conn.commit()
            return cursor.rowcount

    def add_approval(self, record: ApprovalRecord) -> None:
        self._execute(
            "INSERT OR REPLACE INTO approvals VALUES (?,?,?,?,?,?,?,?,?)",
            (record.approval_id, record.task_id, record.subject, record.status,
             record.created_at, _json(record.payload), record.decided_by,
             record.decided_at, record.note),
        )

    def list_approvals(self) -> list[ApprovalRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM approvals ORDER BY created_at DESC"
            ).fetchall()
        return [self._approval_from(r) for r in rows]

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return self._approval_from(row) if row else None

    def update_approval(self, approval_id: str, status: str,
                        decided_by: str = "", note: str = "") -> ApprovalRecord | None:
        record = self.get_approval(approval_id)
        if record is None:
            return None
        record.status = status
        record.decided_by = decided_by
        record.decided_at = iso()
        record.note = note
        self.add_approval(record)
        return record

    def close(self) -> None:
        self._conn.close()


class PostgresStateRepository(IStateRepository):
    """PostgreSQL 状态仓库；psycopg 不可用时由 build_state_repository 回退 SQLite。"""

    def __init__(self, dsn: str) -> None:
        import psycopg  # type: ignore

        self._conn = psycopg.connect(dsn)
        self._lock = threading.RLock()
        with self._lock, self._conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY, session_id TEXT, status TEXT,
                    payload TEXT, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS action_logs (
                    log_id TEXT PRIMARY KEY, task_id TEXT, actor TEXT, action TEXT,
                    detail TEXT, created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS outbox (
                    event_id TEXT PRIMARY KEY, topic TEXT, payload TEXT,
                    published BOOLEAN DEFAULT FALSE, created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY, task_id TEXT, subject TEXT,
                    status TEXT, created_at TEXT, payload TEXT,
                    decided_by TEXT, decided_at TEXT, note TEXT
                );
            """)
            self._conn.commit()

    def _execute(self, sql: str, params: tuple = ()) -> None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(sql, params)
            self._conn.commit()

    @staticmethod
    def _task_from(row: Any) -> TaskRecord:
        return TaskRecord(row[0], row[1], row[2], json.loads(row[3] or "{}"), row[4])

    @staticmethod
    def _approval_from(row: Any) -> ApprovalRecord:
        return ApprovalRecord(row[0], row[1], row[2], row[3], row[4],
                              json.loads(row[5] or "{}"), row[6] or "", row[7] or "", row[8] or "")

    def save_task(self, task: TaskRecord) -> None:
        self._execute(
            "INSERT INTO tasks VALUES (%s,%s,%s,%s,%s) ON CONFLICT (task_id) DO UPDATE SET "
            "session_id=EXCLUDED.session_id, status=EXCLUDED.status, payload=EXCLUDED.payload, "
            "updated_at=EXCLUDED.updated_at",
            (task.task_id, task.session_id, task.status, _json(task.payload), task.updated_at),
        )

    def list_tasks(self) -> list[TaskRecord]:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT * FROM tasks")
            return [self._task_from(r) for r in cur.fetchall()]

    def add_log(self, log: ActionLog) -> None:
        self._execute(
            "INSERT INTO action_logs VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (log_id) DO NOTHING",
            (log.log_id, log.task_id, log.actor, log.action, log.detail, log.created_at),
        )

    def list_logs(self, limit: int = 50) -> list[ActionLog]:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT * FROM action_logs ORDER BY created_at DESC LIMIT %s", (limit,))
            return [ActionLog(r[0], r[1], r[2], r[3], r[4], r[5]) for r in cur.fetchall()]

    def add_outbox(self, record: OutboxRecord) -> None:
        self._execute(
            "INSERT INTO outbox VALUES (%s,%s,%s,%s,%s) ON CONFLICT (event_id) DO NOTHING",
            (record.event_id, record.topic, _json(record.payload), record.published, record.created_at),
        )

    def list_outbox(self) -> list[OutboxRecord]:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT * FROM outbox")
            return [OutboxRecord(r[0], r[1], json.loads(r[2] or "{}"), bool(r[3]), r[4])
                    for r in cur.fetchall()]

    def publish_outbox(self) -> int:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("UPDATE outbox SET published = TRUE WHERE published = FALSE")
            count = cur.rowcount
            self._conn.commit()
            return count

    def add_approval(self, record: ApprovalRecord) -> None:
        self._execute(
            "INSERT INTO approvals VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (approval_id) DO UPDATE SET status=EXCLUDED.status, "
            "decided_by=EXCLUDED.decided_by, decided_at=EXCLUDED.decided_at, note=EXCLUDED.note",
            (record.approval_id, record.task_id, record.subject, record.status,
             record.created_at, _json(record.payload), record.decided_by,
             record.decided_at, record.note),
        )

    def list_approvals(self) -> list[ApprovalRecord]:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT * FROM approvals ORDER BY created_at DESC")
            return [self._approval_from(r) for r in cur.fetchall()]

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("SELECT * FROM approvals WHERE approval_id = %s", (approval_id,))
            row = cur.fetchone()
        return self._approval_from(row) if row else None

    def update_approval(self, approval_id: str, status: str,
                        decided_by: str = "", note: str = "") -> ApprovalRecord | None:
        record = self.get_approval(approval_id)
        if record is None:
            return None
        record.status = status
        record.decided_by = decided_by
        record.decided_at = iso()
        record.note = note
        self.add_approval(record)
        return record

    def close(self) -> None:
        self._conn.close()


def build_state_repository(settings: Any) -> IStateRepository:
    """按配置选择 PostgreSQL / SQLite 状态仓库，psycopg 缺失时安全降级。"""
    if settings.state_backend == "postgres" and settings.database_url:
        try:
            return PostgresStateRepository(settings.database_url)
        except Exception:
            pass
    return SQLiteStateRepository(settings.agent_db_path)
