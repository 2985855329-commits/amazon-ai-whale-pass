"""应用层用例：意图分发 → 混合检索 → Multi-Agent → 生成 → 护栏 → 评估 → 记忆，
以及知识库、Agent 拓扑、可观测看板、Badcase 回流与 CI/CD 回归评测。"""
from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from typing import Any

from ..domain.agent import AGENT_META, HARNESS_SUBSYSTEMS, AgentTask
from ..domain.evaluation import (
    AnswerMetrics, Badcase, BadcaseStatus, EvalCaseResult, EvalSample, FeedbackType,
    RetrievalMetrics,
)
from ..domain.intent import INTENT_META, IntentType, RouteDecision
from ..domain.knowledge import RetrievalResult
from ..domain.memory import (
    ActionLog, ApprovalRecord, ChatTurn, MemoryFact, MemoryStats, OutboxRecord, TaskRecord,
)
from ..domain.observability import GuardrailVerdict
from ..domain.shared import Confidence, DomainEvent, iso, new_id
from ..infrastructure.agents import agent_topology
from ..infrastructure.external.catalog import OFFLINE_PRODUCTS
from ..infrastructure.knowledge_seed import EXAMPLE_QUESTIONS
from ..infrastructure.function_calling import (
    build_listing_messages, extract_json, local_listing_draft,
)
from ..infrastructure.llm import GenerationRequest, LocalQwenAdapter
from .context import ServiceContext
from .dto import (
    ApprovalDecideCommand, ChatCommand, ChatResult, FeedbackCommand, ListingGenerateCommand,
)


class ChatOrchestrationUseCase:
    """主用例：一次运营问答的完整 AgenticRAG 链路。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self, cmd: ChatCommand) -> ChatResult:
        c = self.ctx
        trace_id = c.tracer.start_trace("chat")
        session = c.sessions.get(cmd.session_id or new_id("sess"))
        result, cache_key, should_cache = self._run(cmd, session, trace_id)
        result.trace = c.tracer.as_dict()
        if should_cache:
            c.cache.put(cache_key, c.embedder.encode(cmd.query), result.as_dict())
        return result

    def _run(self, cmd: ChatCommand, session: Any, trace_id: str) -> tuple[ChatResult, str, bool]:
        c = self.ctx
        started = time.perf_counter()
        request_id = new_id("req")
        cache_key = hashlib.md5(
            f"{cmd.query}|{session.recent(1)}".encode("utf-8")
        ).hexdigest()
        base = ChatResult(request_id, session.session_id, trace_id, "")

        with c.tracer.span("chat_request", "Gateway", request_id=request_id):
            with c.tracer.span("prompt_guardrail_input", "Guardrail"):
                verdict = c.guardrail.check_input(cmd.query)
            base.guardrail = verdict.as_dict()
            if not verdict.allowed:
                base.blocked = True
                base.answer = ("请求已被 AI 安全护栏拦截，未进入检索与 Agent 链路。"
                               f"命中规则：{'、'.join(verdict.rules)}。请调整表述后重试。")
                base.latency_ms = (time.perf_counter() - started) * 1000
                c.metrics.inc("request_total")
                c.metrics.inc("guardrail_blocked")
                c.metrics.observe("request_latency_ms", base.latency_ms)
                return base, cache_key, False

            if cmd.idempotency_key:
                replayed = c.idempotency_guard.replay(cmd.idempotency_key)
                if replayed:
                    base = ChatResult(**{**replayed, "cache": {"hit": True, "level": "idempotent_replay"}})
                    return base, cache_key, False

            if cmd.use_cache:
                cached = c.cache.get_exact(cache_key)
                if cached is None:
                    cached = c.cache.get_semantic(
                        c.embedder.encode(cmd.query), c.settings.semantic_cache_threshold
                    )
                if cached:
                    c.metrics.inc("request_total")
                    c.metrics.inc("request_success")
                    c.metrics.inc("cache_hit")
                    return ChatResult(**{**cached, "cache": {
                        "hit": True, "level": c.cache.level, **c.cache.stats(),
                    }}), cache_key, False

            with c.tracer.span("bert_intent_classifier", "IntentClassifier"):
                prediction = c.classifier.classify(cmd.query, session.recent(2))
            route = c.routing_policy.decide(prediction)
            primary = prediction.primary

            with c.tracer.span("agentic_rag", "Retrieval", strategy=route.strategy):
                retrieval = c.pipeline.retrieve(cmd.query, route)

            with c.tracer.span("langgraph_agent_flow", "LangGraph", loops=c.settings.max_graph_steps):
                graph_result = c.graph_flow.run(
                    task_id=new_id("task"), session_id=session.session_id, query=cmd.query,
                    route=route, evidence=[e.as_dict() for e in retrieval.context],
                    session_context=session.recent(2), tenant_id=cmd.tenant_id,
                )
            task, outputs = graph_result.task, graph_result.outputs
            answer = graph_result.answer
            approval_view: dict[str, Any] = {}
            if graph_result.interrupted:
                record = c.state.get_approval(graph_result.approval_id)
                approval_view = record.as_dict() if record else {"approval_id": graph_result.approval_id}
                answer = (
                    f"本轮结论需人工审批后放行（审批单 {graph_result.approval_id}）。"
                    f"待审结论：{answer[:400]}"
                )

            with c.tracer.span("prompt_guardrail_output", "Guardrail"):
                out_verdict = c.guardrail.check_output(answer)
            answer = out_verdict.sanitized_text

            with c.tracer.span("online_evaluation", "Eval"):
                evaluation = self._evaluate(answer, retrieval, primary.intent, task)

            with c.tracer.span("memory_commit", "PostgreSQL/Redis/Milvus"):
                memory_view = self._commit(session, task, route, cmd.query, answer,
                                           graph_result.tokens, evaluation)

            latency = (time.perf_counter() - started) * 1000
            c.metrics.inc("request_total")
            c.metrics.inc("request_success")
            c.metrics.observe("request_latency_ms", latency)
            c.metrics.observe("token_consumption", graph_result.tokens)
            for component, cost in (
                ("intent", prediction.latency_ms), ("retrieval", retrieval.latency_ms),
                ("agents", sum(s.duration_ms for s in task.steps)), ("llm", 1.0 + latency * 0.12),
                ("guardrail", 0.4), ("memory", 0.6),
            ):
                c.metrics.observe("component_latency_ms", cost, {"component": component})

            result = ChatResult(
                request_id=request_id, session_id=session.session_id, trace_id=trace_id,
                answer=answer,
                intent={"intent": primary.intent.value, "label": primary.label,
                        "confidence": round(primary.value, 4),
                        "model": prediction.model_version,
                        "latency_ms": round(prediction.latency_ms, 2)},
                distribution=prediction.distribution(),
                route=route.as_dict(),
                retrieval=retrieval.as_dict(),
                agents={**task.as_dict(), "outputs": [o.as_dict() for o in outputs],
                        "tool_audit": c.tools.audit[-12:]},
                guardrail=out_verdict.as_dict(),
                evaluation=evaluation,
                memory=memory_view,
                approval=approval_view,
                cache={"hit": False, "level": "miss", **c.cache.stats()},
                metrics={"latency_ms": round(latency, 2),
                         "tokens": graph_result.tokens,
                         "graph_thread_id": graph_result.thread_id,
                         "tool_results": graph_result.tool_results,
                         "snapshot": c.metrics.snapshot()},
                warnings=task.warnings + ([route.reason] if route.needs_clarification else []),
                latency_ms=round(latency, 2), tokens=graph_result.tokens,
                model=graph_result.model or c.llm.model,
            )
            if cmd.idempotency_key:
                c.idempotency_guard.commit(cmd.idempotency_key, result.as_dict())
            return result, cache_key, True

    def _evaluate(self, answer: str, retrieval: RetrievalResult,
                  intent: IntentType, task: AgentTask) -> dict[str, Any]:
        c = self.ctx
        sample = next((s for s in c.eval_repo.samples() if s.intent == intent.value), None)
        keywords = sample.keywords if sample else tuple(
            retrieval.context[0].doc.tags if retrieval.context else ()
        )
        relevant = list(sample.expected_doc_ids) if sample else []
        context_ids = [d.doc.doc_id for d in retrieval.context]
        evidence_text = [d.doc.content for d in retrieval.context]
        recall = RetrievalMetrics.recall_at_k(context_ids, relevant, k=5)
        rr = RetrievalMetrics.reciprocal_rank(context_ids, relevant)
        relevance = AnswerMetrics.relevance(answer, keywords)
        faithfulness = AnswerMetrics.faithfulness(answer, evidence_text)
        noise = (sum(1 for d in retrieval.context if d.rerank_score < c.settings.noise_score_floor)
                 / max(1, len(retrieval.context)))
        judge = c.judge.evaluate(answer, evidence_text, relevance, faithfulness)
        return {
            "recall_at_k": round(recall, 3), "reciprocal_rank": round(rr, 3),
            "answer_relevance": round(relevance, 3), "faithfulness": round(faithfulness, 3),
            "noise_rate": round(noise, 3), "judge": judge.as_dict(),
            "evidence_count": len(context_ids), "agent_confidence": round(task.confidence, 3),
            "verdict": judge.verdict,
        }

    def _commit(self, session: Any, task: AgentTask, route: RouteDecision,
                query: str, answer: str, tokens: int, evaluation: dict) -> dict[str, Any]:
        c = self.ctx
        session.add_turn(ChatTurn(query, answer, route.intents[0].value, tokens=tokens))
        c.sessions.save(session)
        c.state.save_task(TaskRecord(task.task_id, session.session_id, task.status.value,
                                     {"route": route.strategy,
                                      "intents": [i.value for i in route.intents]}))
        c.state.add_log(ActionLog.create(task.task_id, "orchestrator", "chat_completed",
                                         f"strategy={route.strategy}, loops={task.loops}"))
        event = DomainEvent.create("ai.response.generated", {
            "task_id": task.task_id, "session_id": session.session_id,
            "faithfulness": evaluation["faithfulness"],
        })
        c.state.add_outbox(OutboxRecord(event.event_id, event.topic, event.payload))
        if task.confidence < 0.68 or route.needs_clarification:
            c.state.add_approval(ApprovalRecord(
                new_id("apr"), task.task_id, "低置信运营结论人工复核", "pending"
            ))
        c.longterm.add(MemoryFact(
            new_id("fact"), f"{query} → {answer[:64]}", Confidence(0.86), "chat_session"
        ))
        c.longterm.decay_all(c.settings.memory_half_life_hours)
        forgotten = c.longterm.forget(c.settings.memory_forget_threshold)
        c.state.publish_outbox()
        return {
            "session_turns": len(session.turns),
            "facts": len(c.longterm.all()),
            "forgotten": forgotten,
            "action_logs": len(c.state.list_logs(1000)),
            "outbox": len(c.state.list_outbox()),
            "approvals": len(c.state.list_approvals()),
            "cache": c.cache.stats(),
        }


class BootstrapUseCase:
    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self) -> dict[str, Any]:
        c = self.ctx
        docs = c.vector_store.all()
        collections: dict[str, int] = {}
        for doc in docs:
            collections[doc.collection] = collections.get(doc.collection, 0) + 1
        return {
            "app": {"name": c.settings.app_name, "version": c.settings.app_version,
                    "architecture": ["interfaces", "application", "domain", "infrastructure"],
                    "stack": ["Python", "FastAPI", "LangChain/LangGraph", "BERT", "BGE-M3",
                              "BGE-Reranker", "PostgreSQL", "Neo4j", "Milvus", "Redis",
                              "Qwen3", "LoRA", "vLLM", "Prometheus", "Grafana"]},
            "intents": c.classifier.intent_labels(),
            "agents": agent_topology(),
            "harness": [dict(item) for item in HARNESS_SUBSYSTEMS],
            "tools": c.tools.describe(),
            "loop": {"max_loops": c.settings.max_agent_loops,
                     "phases": ["PLAN", "ROUTE", "ACT", "OBSERVE", "REFLECT", "SYNTHESIZE"]},
            "knowledge": {"total": len(docs), "collections": collections,
                          "graph_edges": len(c.graph.edges()),
                          "vector_version": c.vector_store.version,
                          "docs": [d.as_dict() for d in docs]},
            "examples": EXAMPLE_QUESTIONS,
            "metrics": c.metrics.snapshot(),
            "business_metrics": c.business_metrics.snapshot(),
            "catalog_source": c.catalog.source_name,
            "memory": MemoryStats(
                sessions=len(c.sessions.all()),
                turns=sum(len(s.turns) for s in c.sessions.all()),
                tasks=len(c.state.list_tasks()), facts=len(c.longterm.all()),
                outbox=len(c.state.list_outbox()),
                approvals=len(c.state.list_approvals()),
                idempotency_keys=c.idempotency_guard.store.count(),
                cache=c.cache.stats(),
            ).as_dict(),
            "evaluation": {"badcases": len(c.badcases.all()),
                           "training_items": len(c.badcases.training_items()),
                           "samples": len(c.eval_repo.samples()),
                           "reports": [r.as_dict() for r in c.eval_repo.reports()]},
            "settings": {"intent_high_confidence": c.settings.intent_high_confidence,
                         "intent_accept_threshold": c.settings.intent_accept_threshold,
                         "rrf_k": c.settings.rrf_k,
                         "context_budget_tokens": c.settings.context_budget_tokens},
        }


class KnowledgeUseCase:
    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self, query: str = "", intent: str = "") -> dict[str, Any]:
        c = self.ctx
        docs = c.vector_store.all()
        if intent:
            docs = [d for d in docs if d.intent.value == intent]
        if query:
            q = query.lower()
            docs = [d for d in docs
                    if q in d.title.lower() or q in d.content.lower()
                    or any(q in t.lower() for t in d.tags)]
        return {"total": len(docs), "docs": [d.as_dict() for d in docs],
                "graph_edges": c.graph.edges(), "vector_version": c.vector_store.version}


class AgentTopologyUseCase:
    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self) -> dict[str, Any]:
        c = self.ctx
        tasks = c.state.list_tasks()
        logs = [log.as_dict() for log in c.state.list_logs(8)]
        return {
            "agents": agent_topology(),
            "harness": [dict(item) for item in HARNESS_SUBSYSTEMS],
            "tools": c.tools.describe(),
            "loop": {"max_loops": c.settings.max_agent_loops,
                     "phases": ["PLAN", "ROUTE", "ACT", "OBSERVE", "REFLECT", "SYNTHESIZE"],
                     "degradation": "工具异常 → Agent 降级 → 协调 Agent 保守汇总"},
            "environment": c.harness.environment.snapshot(
                RouteDecision("single", (IntentType.LISTING_OPTIMIZATION,),
                              ("listing_playbook",), ("coordinator",), False, "")
            ),
            "checkpoints": c.harness.state.checkpoints[-12:],
            "recent_tasks": [{"task_id": t.task_id, "status": t.status,
                              "payload": t.payload} for t in tasks[-8:]],
            "action_logs": logs,
            "tool_audit": c.tools.audit[-10:],
        }


class ObservabilityUseCase:
    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self) -> dict[str, Any]:
        c = self.ctx
        snapshot = c.metrics.snapshot()
        return {
            "metrics": snapshot,
            "business_metrics": c.business_metrics.snapshot(),
            "alerts": c.alert_evaluator.evaluate(snapshot),
            "trace": c.tracer.as_dict(),
            "prometheus": c.metrics.render_prometheus(),
            "memory": {
                "sessions": len(c.sessions.all()), "tasks": len(c.state.list_tasks()),
                "facts": len(c.longterm.all()), "outbox": len(c.state.list_outbox()),
                "approvals": len(c.state.list_approvals()),
                "idempotency_keys": c.idempotency_guard.store.count(),
                "cache": c.cache.stats(),
            },
            "guardrail": {"dfa_words": len(c.guardrail.dfa.words),
                          "injection_patterns": len(c.guardrail.INJECTION_PATTERNS),
                          "exporters": c.tracer.exporter_names},
        }

    def session(self, session_id: str) -> dict[str, Any]:
        return self.ctx.sessions.get(session_id).as_dict()


class FeedbackUseCase:
    """Badcase 回流：负反馈 / 纠偏 / 人工修正 → 训练集 + 评测集 + 检索正负例。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self, cmd: FeedbackCommand) -> dict[str, Any]:
        c = self.ctx
        try:
            feedback_type = FeedbackType(cmd.feedback_type)
        except ValueError:
            feedback_type = FeedbackType.NEGATIVE
        case = Badcase.create(cmd.session_id, cmd.query, cmd.answer, feedback_type,
                              expected_answer=cmd.expected_answer,
                              expected_doc_ids=cmd.expected_doc_ids,
                              intent_hint=cmd.intent_hint)
        c.badcases.add(case)
        triage = c.feedback_loop.triage(case)
        c.badcases.record_training(triage["training_item"])
        c.eval_repo.add_sample(EvalSample(
            triage["eval_item"]["sample_id"], cmd.query,
            cmd.intent_hint or "listing_optimization",
            tuple(cmd.expected_doc_ids), tuple(triage["eval_item"]["keywords"]),
        ))
        if cmd.intent_hint in {i.value for i in IntentType}:
            c.classifier.add_correction(cmd.query, IntentType(cmd.intent_hint))
        positives, negatives = [], []
        for doc_id in cmd.expected_doc_ids:
            doc = c.vector_store.get(doc_id)
            if doc:
                c.vector_store.hot_update(replace(doc,
                                                  positive_feedback=doc.positive_feedback + 1))
                positives.append(doc_id)
        for doc_id in cmd.negative_doc_ids:
            doc = c.vector_store.get(doc_id)
            if doc and doc_id not in positives:
                c.vector_store.hot_update(replace(doc,
                                                  negative_feedback=doc.negative_feedback + 1))
                negatives.append(doc_id)
        c.badcases.mark(case.case_id, BadcaseStatus.LABELED)
        event = DomainEvent.create("badcase.labeled", {"case_id": case.case_id})
        c.state.add_outbox(OutboxRecord(event.event_id, event.topic, event.payload))
        c.metrics.inc("badcase_ingested")
        adopted = 1.0 if feedback_type in (FeedbackType.CORRECTION, FeedbackType.HUMAN_FIX) else 0.0
        c.business_metrics.record("feedback", adopted, {
            "feedback_type": feedback_type.value, "session_id": cmd.session_id,
            "intent_hint": cmd.intent_hint,
        })
        return {
            "badcase": case.as_dict(), "flow": triage,
            "positive_doc_ids": positives, "negative_doc_ids": negatives,
            "vector_version": c.vector_store.version,
            "training_items": len(c.badcases.training_items()),
            "eval_samples": len(c.eval_repo.samples()),
        }


class RegressionUseCase:
    """CI/CD 回归：跑全量评测集，输出六维指标与门禁结论。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self) -> dict[str, Any]:
        c = self.ctx
        c.tracer.start_trace("regression")
        cases: list[EvalCaseResult] = []
        for sample in c.eval_repo.samples():
            started = time.perf_counter()
            try:
                intent = IntentType(sample.intent)
            except ValueError:
                intent = IntentType.LISTING_OPTIMIZATION
            meta = INTENT_META[intent]
            route = RouteDecision("single", (intent,), (meta.collection,), meta.agents,
                                  False, "评测集回归")
            retrieval = c.pipeline.retrieve(sample.query, route)
            gen = c.llm.generate(GenerationRequest(
                query=sample.query, intents=(intent,), evidence=retrieval.context,
                strategy="single", confidence=0.8,
            ))
            context_ids = [d.doc.doc_id for d in retrieval.context]
            relevant = list(sample.expected_doc_ids)
            recall = RetrievalMetrics.recall_at_k(context_ids, relevant, k=5)
            rr = RetrievalMetrics.reciprocal_rank(context_ids, relevant)
            relevance = AnswerMetrics.relevance(gen.answer, sample.keywords)
            faith = AnswerMetrics.faithfulness(
                gen.answer, [d.doc.content for d in retrieval.context]
            )
            noise = (sum(1 for d in retrieval.context if d.rerank_score < c.settings.noise_score_floor)
                     / max(1, len(retrieval.context)))
            judge = c.judge.evaluate(gen.answer,
                                     [d.doc.content for d in retrieval.context],
                                     relevance, faith)
            latency = (time.perf_counter() - started) * 1000
            passed = (recall >= c.settings.eval_recall_at_k_min
                      and faith >= c.settings.eval_faithfulness_min
                      and judge.score >= 0.6)
            cases.append(EvalCaseResult(
                sample.sample_id, sample.query, recall, rr, relevance, faith,
                noise, latency, judge.score, passed,
            ))
        report = c.regression.summarize(cases)
        c.eval_repo.save_report(report)
        c.metrics.observe("eval_pass_rate", report.aggregates["pass_rate"])
        return {"report": report.as_dict(), "trace": c.tracer.as_dict(),
                "metrics": c.metrics.snapshot(),
                "business_metrics": c.business_metrics.snapshot()}


class ComplianceUseCase:
    """合规扫描用例：真实扫描 Listing 文本 → 自动改写 → 指标回流。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self, text: str) -> dict[str, Any]:
        c = self.ctx
        with c.tracer.span("listing_compliance_scan", "Compliance"):
            result = c.compliance_scanner.scan(text)
        c.metrics.inc("compliance_scan_total")
        c.metrics.observe("compliance_pass_rate", result.pass_rate)
        c.business_metrics.record("compliance_scan", result.pass_rate, {
            "risk_level": result.risk_level, "hit_count": len(result.hits),
            "needs_manual_review": result.needs_manual_review,
        })
        return {
            **result.as_dict(),
            "business_metrics": c.business_metrics.snapshot(),
        }


class BusinessUseCase:
    """业务指标看板：合规通过率、文案采用率、ACoS 改善与事件明细。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self) -> dict[str, Any]:
        c = self.ctx
        return {
            "business_metrics": c.business_metrics.snapshot(),
            "events": [e.as_dict() for e in c.business_metrics.events(50)],
            "catalog_source": c.catalog.source_name,
            "llm_model": c.llm.model,
        }


class ListingGenerationUseCase:
    """真实 Listing 生成：商品快照 + 关键词 + 检索证据 -> LLM JSON -> 合规扫描 -> 审批。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self, cmd: ListingGenerateCommand) -> dict[str, Any]:
        c = self.ctx
        query = (cmd.query or cmd.product_hint).strip()
        if not query:
            raise ValueError("query 或 product_hint 至少填写一个")
        session = c.sessions.get(cmd.session_id or new_id("sess"))
        route = RouteDecision(
            strategy="single", intents=(IntentType.LISTING_OPTIMIZATION,),
            collections=("listing_playbook", "keyword_corpus"),
            agents=("warehouse", "risk", "coordinator"),
            needs_clarification=False, reason="Listing 生成专用链路",
        )
        retrieval = c.pipeline.retrieve(query, route)
        lookup_text = cmd.product_hint or query
        asin_result = c.tools.call("asin_lookup", {"query": lookup_text})
        kw_result = c.tools.call("keyword_research", {"query": lookup_text})
        product = asin_result.payload if asin_result.ok else {}
        keywords = kw_result.payload if kw_result.ok else {}
        evidence = [e.doc.content for e in retrieval.context]

        system, user = build_listing_messages(
            query, evidence, product, keywords,
            c.settings.listing_title_limit, c.settings.listing_bullet_limit,
            cmd.tone, cmd.target_audience,
        )
        req = GenerationRequest(
            query=query, intents=(IntentType.LISTING_OPTIMIZATION,),
            evidence=retrieval.context, strategy="single",
            session_context=session.recent(2),
        )
        with c.tracer.span("listing_llm_generate", "LLM", model=c.llm.model):
            gen = c.llm.generate(
                req, messages=[{"role": "system", "content": system},
                               {"role": "user", "content": user}],
            )
        draft = extract_json(gen.answer)
        local_fallback = local_listing_draft(
            query, product, keywords, evidence,
            c.settings.listing_title_limit, c.settings.listing_bullet_limit,
        )
        if not draft.get("title") or len(draft.get("bullets") or []) < 5:
            draft = {**local_fallback, "warnings": ["模型未返回结构化 JSON，已降级为本地证据草稿"]}
        draft["title"] = str(draft["title"])[: c.settings.listing_title_limit]
        bullets = [str(b) for b in (draft.get("bullets") or [])[:5]]
        while len(bullets) < 5:
            bullets.append(local_fallback["bullets"][len(bullets)])
        draft["bullets"] = [b[: c.settings.listing_bullet_limit] for b in bullets]

        scan_text = "\n".join([draft["title"], *draft["bullets"]])
        with c.tracer.span("listing_compliance_scan", "Compliance"):
            scan = c.compliance_scanner.scan(scan_text)
        c.metrics.inc("listing_optimization_total")
        c.metrics.observe("token_consumption", gen.total_tokens)
        c.business_metrics.record("listing_optimization", scan.pass_rate, {
            "asin": product.get("asin", ""), "risk_level": scan.risk_level,
            "model": gen.model,
        })

        needs_approval = scan.needs_manual_review or scan.risk_level == "high"
        approval: dict[str, Any] = {}
        if needs_approval:
            record = ApprovalRecord(
                new_id("apr"), new_id("task"), "Listing 文案上架前人工复核",
                "approved" if cmd.auto_approve else "pending",
                payload={"kind": "listing", "tenant_id": cmd.tenant_id,
                         "title": draft["title"], "bullets": draft["bullets"],
                         "risk_level": scan.risk_level},
                decided_by="auto-policy" if cmd.auto_approve else "",
            )
            c.state.add_approval(record)
            approval = record.as_dict()

        session.add_turn(ChatTurn(query, draft["title"], "listing_optimization", tokens=gen.total_tokens))
        c.sessions.save(session)
        return {
            **draft,
            "compliance": scan.as_dict(),
            "approval": approval,
            "product": product,
            "keywords": keywords,
            "evidence": [e.as_dict() for e in retrieval.context],
            "model": gen.model,
            "tokens": gen.total_tokens,
            "session_id": session.session_id,
            "business_metrics": c.business_metrics.snapshot(),
            "trace": c.tracer.as_dict(),
        }


class ApprovalUseCase:
    """人工审批：列出待审项，或对 LangGraph 断点 / Listing 草稿做决策。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def list(self, tenant_id: str = "") -> list[dict[str, Any]]:
        records = self.ctx.state.list_approvals()
        if tenant_id:
            records = [a for a in records
                       if a.payload.get("tenant_id", "") in ("", tenant_id)]
        return [a.as_dict() for a in records]

    def decide(self, cmd: ApprovalDecideCommand) -> dict[str, Any]:
        c = self.ctx
        record = c.state.get_approval(cmd.approval_id)
        if record is None:
            raise ValueError(f"审批记录不存在: {cmd.approval_id}")
        if cmd.tenant_id and record.payload.get("tenant_id", "") not in ("", cmd.tenant_id):
            raise ValueError("无权处理其他租户的审批")
        if record.status != "pending":
            raise ValueError(f"审批已处理: {record.status}")
        status = "approved" if cmd.approved else "rejected"
        thread_id = str(record.payload.get("thread_id", ""))
        if not thread_id:
            updated = c.state.update_approval(
                cmd.approval_id, status, cmd.decided_by, cmd.note
            )
            return {"approval": updated.as_dict() if updated else {},
                    "resumed_graph": False,
                    "answer": ("Listing 草稿已批准，可进入发布流程。" if cmd.approved
                               else "Listing 草稿已驳回，请修正后重新生成。")}

        result = c.graph_flow.resume(
            cmd.approval_id, cmd.approved, cmd.decided_by, cmd.note, cmd.tenant_id,
        )
        verdict = c.guardrail.check_output(result.answer)
        answer = verdict.sanitized_text
        session = c.sessions.get(result.task.session_id)
        session.add_turn(ChatTurn(result.task.query, answer, "human_approval"))
        c.sessions.save(session)
        return {
            "approval": c.state.get_approval(cmd.approval_id).as_dict(),
            "resumed_graph": True,
            "answer": answer,
            "task": result.task.as_dict(),
            "outputs": [o.as_dict() for o in result.outputs],
            "warnings": result.warnings,
            "trace": c.tracer.as_dict(),
        }


class RetrievalEvaluationUseCase:
    """运行可重复检索评测，输出 Recall@K / MRR / Faithfulness 与 provider 信息。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self, k: int = 5) -> dict[str, Any]:
        c = self.ctx
        with c.tracer.span("retrieval_evaluation", "Eval"):
            report = c.retrieval_eval.run(k=k)
        c.metrics.observe("retrieval_recall_at_k", report["aggregates"]["recall_at_k"])
        c.metrics.observe("retrieval_mrr", report["aggregates"]["mrr"])
        c.metrics.observe("retrieval_faithfulness", report["aggregates"]["faithfulness"])
        return {
            **report,
            "providers": c.providers,
            "thresholds": {
                "recall_at_k": c.settings.eval_recall_at_k_min,
                "mrr": c.settings.eval_mrr_min,
                "faithfulness": c.settings.eval_faithfulness_min,
            },
            "report_path": c.settings.eval_report_path,
            "trace": c.tracer.as_dict(),
        }


class BusinessDataUseCase:
    """商品 / Listing / 广告 / 订单 / FBA 库存 / 运营分析查询。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def list(self, entity: str, limit: int = 100) -> dict[str, Any]:
        return {
            "entity": entity,
            "items": self.ctx.business_data.list(entity, limit),
            "analytics": self.ctx.business_data.analytics(),
        }

    def analytics(self) -> dict[str, Any]:
        return {
            "analytics": self.ctx.business_data.analytics(),
            "business_metrics": self.ctx.business_metrics.snapshot(),
            "catalog_source": self.ctx.catalog.source_name,
            "sp_api_configured": self.ctx.sp_api.configured,
        }


class DataSyncUseCase:
    """SP-API 优先的数据同步；无凭证或调用失败时回退离线商品数据。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def execute(self, entity: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        c = self.ctx
        params = params or {}
        client = c.sp_api
        store = c.business_data
        source = "sp_api" if client.configured else "offline-dataset"
        warnings: list[str] = []
        count = 0

        try:
            if entity == "products":
                asins = [str(x) for x in params.get("asins", [])] or list(OFFLINE_PRODUCTS)
                if client.configured:
                    for asin in asins:
                        payload = client.catalog_item(asin)
                        store.upsert("products", asin, payload.get("item", payload), source)
                        count += 1
                else:
                    count = store.seed(OFFLINE_PRODUCTS)
            elif entity == "listings":
                if client.configured:
                    payload = client.listings(str(params.get("seller_id", "")))
                    for item in payload.get("listings", []):
                        sku = str(item.get("sku", ""))
                        if sku:
                            store.upsert("listings", sku, item, source)
                            count += 1
                else:
                    count = store.seed(OFFLINE_PRODUCTS)
            elif entity == "orders":
                if client.configured:
                    payload = client.orders(str(params.get("created_after", "2026-01-01T00:00:00Z")))
                    for item in payload.get("orders", []):
                        order_id = str(item.get("orderId", ""))
                        if order_id:
                            store.upsert("orders", order_id, {
                                "asin": item.get("asin", ""),
                                "quantity": int(item.get("quantity", 1)),
                                "revenue": float((item.get("orderTotal") or {}).get("Amount", 0)),
                                "status": item.get("orderStatus", "Pending"),
                                "purchased_at": item.get("purchaseDate", iso()),
                            }, source)
                            count += 1
                else:
                    count = store.seed(OFFLINE_PRODUCTS)
            elif entity == "fba_inventory":
                if client.configured:
                    payload = client.fba_inventory()
                    for item in payload.get("inventorySummaries", []):
                        sku = str(item.get("sellerSku", ""))
                        if sku:
                            store.upsert("fba_inventory", sku, {
                                "asin": item.get("asin", ""),
                                "available": int(item.get("inventoryDetails", {}).get(
                                    "fulfillableQuantity", 0)),
                                "inbound": int(item.get("inventoryDetails", {}).get(
                                    "inboundWorkingQuantity", 0)),
                                "reserved": int(item.get("inventoryDetails", {}).get(
                                    "reservedQuantity", 0)),
                            }, source)
                            count += 1
                else:
                    count = store.seed(OFFLINE_PRODUCTS)
            elif entity in ("order_fulfillment", "fba_replenishment"):
                # 履约与补货明细由离线种子或 SP-API 订单/FBA 接口派生
                count = store.seed(OFFLINE_PRODUCTS)
            elif entity == "ad_metrics":
                if client.configured:
                    payload = client.advertising_report(
                        str(params.get("profile_id", "")),
                        str(params.get("report_type", "spCampaigns")),
                    )
                    for item in payload.get("reports", []):
                        report_id = str(item.get("reportId", ""))
                        if report_id:
                            store.upsert("ad_metrics", report_id, item, source)
                            count += 1
                else:
                    count = store.seed(OFFLINE_PRODUCTS)
            else:
                raise ValueError(f"不支持同步的实体: {entity}")
        except Exception as exc:
            warnings.append(f"SP-API 同步失败，已回退离线数据: {exc}")
            count = store.seed(OFFLINE_PRODUCTS)
            source = "offline-dataset-fallback"

        c.metrics.inc("data_sync_total")
        c.business_metrics.record("data_sync", 1.0, {"entity": entity, "source": source})
        return {
            "entity": entity, "source": source, "synced": count,
            "warnings": warnings, "analytics": store.analytics(),
            "business_metrics": c.business_metrics.snapshot(),
        }
