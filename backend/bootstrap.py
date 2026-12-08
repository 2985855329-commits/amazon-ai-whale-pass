"""组合根（Composition Root）：唯一负责装配依赖的位置。

领域层与应用层只见端口协议；替换真实中间件（PostgreSQL / Milvus / Neo4j /
Redis / vLLM / Prometheus）只需在此处切换适配器实现。
"""
from __future__ import annotations

from .application.context import ServiceContext
from .application.retrieval_pipeline import RetrievalPipeline
from .application.use_cases import (
    AgentTopologyUseCase, ApprovalUseCase, BootstrapUseCase, BusinessDataUseCase,
    BusinessUseCase, ChatOrchestrationUseCase, ComplianceUseCase, DataSyncUseCase,
    FeedbackUseCase, KnowledgeUseCase, ListingGenerationUseCase, ObservabilityUseCase,
    RegressionUseCase, RetrievalEvaluationUseCase,
)
from .config import settings
from .domain.agent import (
    EnvironmentSubsystem, FeedbackSubsystem, Harness, InstructionSubsystem,
    LoopController, PlannerService, StateSubsystem,
)
from .domain.business_metrics import BusinessMetricsStore
from .domain.compliance import ComplianceScanner
from .domain.evaluation import FeedbackLoopService, LLMJudge, RegressionService
from .domain.intent import IntentRoutingPolicy
from .domain.knowledge import ContextBudgetService, RRFusionService
from .domain.memory import ConfidenceDecayService, ForgettingPolicy, IdempotencyGuard
from .domain.observability import (
    AlertEvaluator, AlertRule, MetricsCollector, PromptGuardrail, Tracer,
)
from .infrastructure.agents import build_agents, build_tool_subsystem
from .infrastructure.evaluation_store import InMemoryBadcaseRepository, InMemoryEvalRepository
from .infrastructure.intent_classifier import build_intent_classifier
from .infrastructure.knowledge_seed import DOCUMENTS, GRAPH_EDGES
from .infrastructure.langgraph_flow import LangGraphAgentFlow
from .infrastructure.business_data import BusinessDataStore
from .infrastructure.external.catalog import OFFLINE_PRODUCTS, build_catalog
from .infrastructure.external.sp_api import build_sp_api_client
from .infrastructure.llm import LocalQwenAdapter
from .infrastructure.llm_remote import RemoteLLMAdapter
from .infrastructure.cache import build_cache_store
from .infrastructure.persistence import (
    InMemoryIdempotencyStore, InMemoryLongTermMemory, InMemorySessionRepository,
    build_state_repository,
)
from .infrastructure.tasks import TaskDispatcher, register_task
from .infrastructure.real_retrieval import build_retrieval_adapters, retrieval_providers
from .infrastructure.retrieval import HybridQueryRewriter, InMemoryBM25Index, InMemoryGraphStore
from .infrastructure.retrieval_eval import RetrievalEvaluator
from .infrastructure.telemetry import (
    LangfuseTraceExporter, LangSmithTraceExporter, PrometheusMetricsSink,
)


class Container:
    def __init__(self) -> None:
        s = settings

        # --- 检索基础设施（BGE-M3 / pgvector / Reranker 可插拔） ---
        embedder, vector_store, reranker = build_retrieval_adapters(s)
        vector_store.upsert(DOCUMENTS, embedder)
        bm25 = InMemoryBM25Index(DOCUMENTS)
        graph = InMemoryGraphStore(GRAPH_EDGES, DOCUMENTS)
        rewriter = HybridQueryRewriter(graph)
        providers = retrieval_providers(embedder, vector_store, reranker)
        fusion = RRFusionService(s.rrf_k, weights={
            "dense": s.dense_weight, "sub_query": 0.80, "hyde": s.hyde_weight,
            "sparse": s.sparse_weight, "bm25": 0.90, "graph": s.graph_weight,
        })
        budget = ContextBudgetService(s.context_budget_tokens, s.context_top_k)

        # --- 可观测 & 护栏 ---
        metrics = MetricsCollector([PrometheusMetricsSink()])
        tracer = Tracer([LangfuseTraceExporter(), LangSmithTraceExporter()])
        guardrail = PromptGuardrail()
        alert_evaluator = AlertEvaluator([
            AlertRule("latency_p95_ms", s.latency_critical_ms, "gt", "critical",
                      "P95 推理延迟超过红线，检查检索与 vLLM 队列"),
            AlertRule("success_rate", s.success_rate_warn, "lt", "warning",
                      "请求成功率低于 95%，检查工具链路降级"),
            AlertRule("token_total", s.token_budget_per_request * 8, "gt", "info",
                      "Token 消耗接近预算，检查上下文裁剪策略"),
        ])

        # --- 意图 / Agent / LLM ---
        classifier, intent_provider = build_intent_classifier(s)
        routing_policy = IntentRoutingPolicy(
            s.intent_high_confidence, s.intent_accept_threshold,
            s.intent_secondary_delta, s.max_parallel_intents,
        )
        catalog = build_catalog()
        sp_api = build_sp_api_client(s)
        business_data = BusinessDataStore(s.business_db_path)
        if not business_data.list("products", 1):
            business_data.seed(OFFLINE_PRODUCTS)
        tools = build_tool_subsystem(vector_store, catalog, business_data)
        agents = build_agents()
        harness = Harness(
            InstructionSubsystem(), tools,
            EnvironmentSubsystem(s.max_agent_loops, s.max_tool_calls_per_step),
            StateSubsystem(), FeedbackSubsystem(), LoopController(s.max_agent_loops),
        )
        planner = PlannerService()
        if s.llm_provider == "remote" and s.llm_base_url and s.llm_api_key:
            llm = RemoteLLMAdapter(
                s.llm_base_url, s.llm_api_key, s.llm_model or "default", s.llm_timeout,
                s.llm_max_retries, s.llm_retry_backoff, s.llm_temperature, s.llm_max_tokens,
            )
        else:
            llm = LocalQwenAdapter()

        # --- 记忆与状态（SQLite 持久化 + LangGraph 检查点） ---
        sessions = InMemorySessionRepository()
        state = build_state_repository(s)
        graph_flow = LangGraphAgentFlow(
            s, llm, tools, planner, state, harness.instruction,
        )
        dispatcher = TaskDispatcher(s.celery_broker_url, s.celery_result_backend)
        idempotency_guard = IdempotencyGuard(InMemoryIdempotencyStore())
        longterm = InMemoryLongTermMemory(s.memory_forget_threshold)
        cache = build_cache_store(s)
        providers.update({
            "state_store": type(state).__name__.replace("StateRepository", "").lower(),
            "cache": cache.provider,
            "tasks": dispatcher.provider,
            "intent": intent_provider,
        })
        decay = ConfidenceDecayService(s.memory_half_life_hours)
        forgetting = ForgettingPolicy(s.memory_forget_threshold)

        # --- 评估闭环 ---
        badcases = InMemoryBadcaseRepository()
        eval_repo = InMemoryEvalRepository()
        feedback_loop = FeedbackLoopService()
        judge = LLMJudge()
        regression = RegressionService({
            "recall_at_k": s.eval_recall_at_k_min,
            "mrr": s.eval_mrr_min,
            "faithfulness": s.eval_faithfulness_min,
            "answer_relevance": s.eval_answer_relevance_min,
            "noise_rate": s.eval_noise_rate_max,
            "latency_p95_ms": s.eval_latency_p95_max_ms,
        })

        pipeline = RetrievalPipeline(
            rewriter, embedder, vector_store, bm25, graph, reranker,
            fusion, budget, s, tracer,
        )
        retrieval_eval = RetrievalEvaluator(
            pipeline, classifier, routing_policy, llm,
            s.eval_cases_path, s.eval_report_path,
        )

        self.ctx = ServiceContext(
            settings=s, classifier=classifier, routing_policy=routing_policy,
            pipeline=pipeline, planner=planner, harness=harness, graph_flow=graph_flow,
            retrieval_eval=retrieval_eval, providers=providers, tasks=dispatcher,
            business_data=business_data, sp_api=sp_api,
            tools=tools, agents=agents, llm=llm, sessions=sessions, state=state,
            idempotency_guard=idempotency_guard, longterm=longterm, cache=cache,
            decay=decay, forgetting=forgetting, tracer=tracer, metrics=metrics,
            guardrail=guardrail, alert_evaluator=alert_evaluator,
            badcases=badcases, eval_repo=eval_repo, feedback_loop=feedback_loop,
            judge=judge, regression=regression, vector_store=vector_store,
            graph=graph, embedder=embedder, catalog=catalog,
            compliance_scanner=ComplianceScanner(), business_metrics=BusinessMetricsStore(),
        )

        self.chat = ChatOrchestrationUseCase(self.ctx)
        self.bootstrap = BootstrapUseCase(self.ctx)
        self.knowledge = KnowledgeUseCase(self.ctx)
        self.agents = AgentTopologyUseCase(self.ctx)
        self.observability = ObservabilityUseCase(self.ctx)
        self.feedback = FeedbackUseCase(self.ctx)
        self.regression = RegressionUseCase(self.ctx)
        self.compliance = ComplianceUseCase(self.ctx)
        self.business = BusinessUseCase(self.ctx)
        self.listing = ListingGenerationUseCase(self.ctx)
        self.approval = ApprovalUseCase(self.ctx)
        self.retrieval_eval = RetrievalEvaluationUseCase(self.ctx)
        self.business_data = BusinessDataUseCase(self.ctx)
        self.data_sync = DataSyncUseCase(self.ctx)


container = Container()


@register_task("compliance_scan")
def _task_compliance(payload: dict) -> dict:
    return container.compliance.execute(payload["text"])


@register_task("listing_generate")
def _task_listing(payload: dict) -> dict:
    return container.listing.execute(ListingGenerateCommand(**payload))


@register_task("retrieval_evaluate")
def _task_eval(payload: dict) -> dict:
    return container.retrieval_eval.execute(int(payload.get("k", 5)))


@register_task("sync_business_data")
def _task_sync(payload: dict) -> dict:
    return container.data_sync.execute(payload["entity"], payload.get("params"))


celery_app = container.ctx.tasks.app
