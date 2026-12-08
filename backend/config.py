"""全局配置对象：领域策略阈值、Harness 约束、评估基线。

支持环境变量注入（真实部署用），未设置时保持不可变 dataclass 默认值，
保证领域策略可测试、可复现。
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "亚马逊智能运营平台"
    app_version: str = "1.1.0"

    # --- 意图分流（微调 BERT 分类头） ---
    intent_provider: str = "proxy"  # proxy | bert（bert 需 training/artifacts 权重，缺失自动回落）
    intent_model_path: str = ""
    intent_thresholds_path: str = ""
    intent_device: str = "cpu"
    intent_max_length: int = 128
    intent_high_confidence: float = 0.72
    intent_accept_threshold: float = 0.38
    intent_secondary_delta: float = 0.38
    max_parallel_intents: int = 3

    # --- 真实检索组件（可选，未安装依赖时自动降级） ---
    embedding_provider: str = "hash"  # hash | bge-m3
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    vector_store: str = "memory"  # memory | pgvector
    database_url: str = ""
    reranker_provider: str = "heuristic"  # heuristic | bge-reranker
    reranker_model: str = "BAAI/bge-reranker-base"
    eval_cases_path: str = "evals/retrieval_cases.json"
    eval_report_path: str = "evals/retrieval_report.json"

    # --- 混合检索 ---
    rrf_k: int = 60
    recall_top_k: int = 8
    context_top_k: int = 5
    context_budget_tokens: int = 1100
    vector_dim: int = 96
    dense_weight: float = 1.0
    sparse_weight: float = 0.85
    graph_weight: float = 0.6
    hyde_weight: float = 0.7
    semantic_cache_threshold: float = 0.93
    noise_score_floor: float = 0.32

    # --- Harness / Loop Engineering ---
    max_agent_loops: int = 3
    max_tool_calls_per_step: int = 4
    min_evidence_docs: int = 2
    agent_low_confidence: float = 0.45

    # --- 记忆 ---
    memory_half_life_hours: float = 72.0
    memory_forget_threshold: float = 0.18
    short_term_ttl_seconds: int = 900
    cache_l1_capacity: int = 64
    cache_l3_ttl_seconds: int = 1800

    # --- 可观测 & 安全护栏 ---
    latency_warn_ms: int = 1200
    latency_critical_ms: int = 2500
    success_rate_warn: float = 0.95
    token_budget_per_request: int = 4096

    # --- 评估基线（CI/CD 回归门禁） ---
    eval_recall_at_k_min: float = 0.70
    eval_mrr_min: float = 0.60
    eval_faithfulness_min: float = 0.70
    eval_answer_relevance_min: float = 0.65
    eval_noise_rate_max: float = 0.40
    eval_latency_p95_max_ms: int = 2500

    # --- 大模型接入（LLM_PROVIDER=local|remote） ---
    llm_provider: str = "local"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout: int = 30
    llm_max_retries: int = 2
    llm_retry_backoff: float = 0.6
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1600

    # --- 企业后端：状态库 / 缓存 / 任务 / 权限 ---
    state_backend: str = "sqlite"  # sqlite | postgres
    redis_url: str = ""
    cache_backend: str = "memory"  # memory | redis
    celery_broker_url: str = ""
    celery_result_backend: str = ""
    auth_enabled: bool = False
    api_keys: str = ""  # key1:tenant1,key2:tenant2
    tenant_header: str = "x-tenant-id"

    # --- SP-API / 业务数据 ---
    catalog_source: str = "offline"  # offline | sp_api
    business_db_path: str = "data/business.sqlite3"
    sp_api_endpoint: str = "https://sellingpartnerapi-na.amazon.com"
    sp_api_token_url: str = "https://api.amazon.com/auth/o2/token"
    sp_api_client_id: str = ""
    sp_api_client_secret: str = ""
    sp_api_refresh_token: str = ""
    sp_api_seller_id: str = ""
    sp_api_marketplace_id: str = "US"
    sp_api_advertising_endpoint: str = "https://advertising-api.amazon.com"

    # --- LangGraph / 状态持久化 / 人工审批 ---
    agent_db_path: str = "data/agent_state.sqlite3"
    max_graph_steps: int = 6
    approval_confidence_threshold: float = 0.68
    listing_title_limit: int = 200
    listing_bullet_limit: int = 500

    @classmethod
    def from_env(cls) -> "Settings":
        base = cls()
        return cls(
            app_name=os.getenv("APP_NAME", base.app_name),
            app_version=os.getenv("APP_VERSION", base.app_version),
            intent_provider=os.getenv("INTENT_PROVIDER", base.intent_provider).lower(),
            intent_model_path=os.getenv("INTENT_MODEL_PATH", base.intent_model_path),
            intent_thresholds_path=os.getenv("INTENT_THRESHOLDS_PATH", base.intent_thresholds_path),
            intent_device=os.getenv("INTENT_DEVICE", base.intent_device),
            intent_max_length=_env_int("INTENT_MAX_LENGTH", base.intent_max_length),
            intent_high_confidence=_env_float("INTENT_HIGH_CONFIDENCE", base.intent_high_confidence),
            intent_accept_threshold=_env_float("INTENT_ACCEPT_THRESHOLD", base.intent_accept_threshold),
            intent_secondary_delta=_env_float("INTENT_SECONDARY_DELTA", base.intent_secondary_delta),
            max_parallel_intents=_env_int("MAX_PARALLEL_INTENTS", base.max_parallel_intents),
            rrf_k=_env_int("RRF_K", base.rrf_k),
            recall_top_k=_env_int("RECALL_TOP_K", base.recall_top_k),
            context_top_k=_env_int("CONTEXT_TOP_K", base.context_top_k),
            context_budget_tokens=_env_int("CONTEXT_BUDGET_TOKENS", base.context_budget_tokens),
            vector_dim=_env_int("VECTOR_DIM", base.vector_dim),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", base.embedding_provider).lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", base.embedding_model),
            embedding_device=os.getenv("EMBEDDING_DEVICE", base.embedding_device),
            vector_store=os.getenv("VECTOR_STORE", base.vector_store).lower(),
            database_url=os.getenv("DATABASE_URL", base.database_url),
            reranker_provider=os.getenv("RERANKER_PROVIDER", base.reranker_provider).lower(),
            reranker_model=os.getenv("RERANKER_MODEL", base.reranker_model),
            eval_cases_path=os.getenv("EVAL_CASES_PATH", base.eval_cases_path),
            eval_report_path=os.getenv("EVAL_REPORT_PATH", base.eval_report_path),
            max_agent_loops=_env_int("MAX_AGENT_LOOPS", base.max_agent_loops),
            token_budget_per_request=_env_int("TOKEN_BUDGET_PER_REQUEST", base.token_budget_per_request),
            llm_provider=os.getenv("LLM_PROVIDER", base.llm_provider).lower(),
            llm_base_url=os.getenv("LLM_BASE_URL", base.llm_base_url),
            llm_api_key=os.getenv("LLM_API_KEY", base.llm_api_key),
            llm_model=os.getenv("LLM_MODEL", base.llm_model),
            llm_timeout=_env_int("LLM_TIMEOUT", base.llm_timeout),
            llm_max_retries=_env_int("LLM_MAX_RETRIES", base.llm_max_retries),
            llm_retry_backoff=_env_float("LLM_RETRY_BACKOFF", base.llm_retry_backoff),
            llm_temperature=_env_float("LLM_TEMPERATURE", base.llm_temperature),
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", base.llm_max_tokens),
            state_backend=os.getenv("STATE_BACKEND", base.state_backend).lower(),
            redis_url=os.getenv("REDIS_URL", base.redis_url),
            cache_backend=os.getenv("CACHE_BACKEND", base.cache_backend).lower(),
            celery_broker_url=os.getenv("CELERY_BROKER_URL", base.celery_broker_url),
            celery_result_backend=os.getenv("CELERY_RESULT_BACKEND", base.celery_result_backend),
            auth_enabled=_env_bool("AUTH_ENABLED", base.auth_enabled),
            api_keys=os.getenv("API_KEYS", base.api_keys),
            tenant_header=os.getenv("TENANT_HEADER", base.tenant_header).lower(),
            catalog_source=os.getenv("CATALOG_SOURCE", base.catalog_source).lower(),
            business_db_path=os.getenv("BUSINESS_DB_PATH", base.business_db_path),
            sp_api_endpoint=os.getenv("SP_API_ENDPOINT", base.sp_api_endpoint),
            sp_api_token_url=os.getenv("SP_API_TOKEN_URL", base.sp_api_token_url),
            sp_api_client_id=os.getenv("SP_API_CLIENT_ID", base.sp_api_client_id),
            sp_api_client_secret=os.getenv("SP_API_CLIENT_SECRET", base.sp_api_client_secret),
            sp_api_refresh_token=os.getenv("SP_API_REFRESH_TOKEN", base.sp_api_refresh_token),
            sp_api_seller_id=os.getenv("SP_API_SELLER_ID", base.sp_api_seller_id),
            sp_api_marketplace_id=os.getenv("SP_API_MARKETPLACE_ID", base.sp_api_marketplace_id),
            sp_api_advertising_endpoint=os.getenv(
                "SP_API_ADVERTISING_ENDPOINT", base.sp_api_advertising_endpoint
            ),
            agent_db_path=os.getenv("AGENT_DB_PATH", base.agent_db_path),
            max_graph_steps=_env_int("MAX_GRAPH_STEPS", base.max_graph_steps),
            approval_confidence_threshold=_env_float(
                "APPROVAL_CONFIDENCE_THRESHOLD", base.approval_confidence_threshold
            ),
            listing_title_limit=_env_int("LISTING_TITLE_LIMIT", base.listing_title_limit),
            listing_bullet_limit=_env_int("LISTING_BULLET_LIMIT", base.listing_bullet_limit),
        )


settings = Settings.from_env()
