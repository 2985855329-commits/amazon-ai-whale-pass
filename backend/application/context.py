"""用例上下文：由组合根（bootstrap.py）完成依赖注入，应用层只依赖端口协议。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import Settings


@dataclass
class ServiceContext:
    settings: Settings
    classifier: Any
    routing_policy: Any
    pipeline: Any
    planner: Any
    harness: Any
    graph_flow: Any
    retrieval_eval: Any
    providers: Any
    tasks: Any
    business_data: Any
    sp_api: Any
    tools: Any
    agents: Any
    llm: Any
    sessions: Any
    state: Any
    idempotency_guard: Any
    longterm: Any
    cache: Any
    decay: Any
    forgetting: Any
    tracer: Any
    metrics: Any
    guardrail: Any
    alert_evaluator: Any
    badcases: Any
    eval_repo: Any
    feedback_loop: Any
    judge: Any
    regression: Any
    vector_store: Any
    graph: Any
    embedder: Any
    catalog: Any
    compliance_scanner: Any
    business_metrics: Any
