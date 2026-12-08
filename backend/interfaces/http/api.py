"""HTTP 接口层：把请求翻译为应用层命令，把 DTO 翻译为响应，不含业务规则。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse

from ...application.dto import (
    ApprovalDecideCommand, ChatCommand, FeedbackCommand, ListingGenerateCommand,
)
from .schemas import (
    ApprovalDecideRequest, ChatRequest, ComplianceScanRequest, FeedbackRequest,
    ListingGenerateRequest,
)

router = APIRouter(prefix="/api/v1")


def _container(request: Request):
    return request.app.state.container


def _tenant(request: Request) -> str:
    return str(getattr(request.state, "tenant_id", "") or "")


@router.get("/bootstrap", summary="前端初始化数据：意图 / Agent / 知识库 / 指标")
def bootstrap(request: Request):
    return _container(request).bootstrap.execute()


@router.post("/chat", summary="运营问答主链路：意图→检索→Agent→生成→护栏→评估→记忆")
def chat(payload: ChatRequest, request: Request):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    result = _container(request).chat.execute(ChatCommand(
        query=query, session_id=payload.session_id,
        idempotency_key=payload.idempotency_key, use_cache=payload.use_cache,
        tenant_id=_tenant(request),
    ))
    return result.as_dict()


@router.get("/knowledge", summary="知识库文档与图谱")
def knowledge(request: Request, q: str = "", intent: str = ""):
    return _container(request).knowledge.execute(q, intent)


@router.get("/agents", summary="Agent 拓扑、Harness 子系统与工具注册")
def agents(request: Request):
    return _container(request).agents.execute()


@router.get("/dashboard", summary="Prometheus 指标、Trace、告警与记忆统计")
def dashboard(request: Request):
    return _container(request).observability.execute()


@router.get("/sessions/{session_id}", summary="会话短期记忆")
def session(request: Request, session_id: str):
    return _container(request).observability.session(session_id)


@router.post("/feedback", summary="负反馈 / 纠偏 / 人工修正回流 Badcase")
def feedback(payload: FeedbackRequest, request: Request):
    result = _container(request).feedback.execute(FeedbackCommand(
        session_id=payload.session_id, query=payload.query, answer=payload.answer,
        feedback_type=payload.feedback_type, expected_answer=payload.expected_answer,
        expected_doc_ids=payload.expected_doc_ids,
        negative_doc_ids=payload.negative_doc_ids, intent_hint=payload.intent_hint,
    ))
    return result


@router.post("/evaluations/run", summary="运行 CI/CD 全量回归评测")
def run_evaluation(request: Request):
    return _container(request).regression.execute()


@router.get("/evaluations", summary="评测报告、Badcase 池与回流数据集")
def evaluations(request: Request):
    c = _container(request).ctx
    return {
        "reports": [r.as_dict() for r in c.eval_repo.reports()],
        "badcases": [b.as_dict() for b in c.badcases.all()],
        "training_items": c.badcases.training_items()[-8:],
        "samples": [{"sample_id": s.sample_id, "query": s.query, "intent": s.intent,
                     "expected_doc_ids": list(s.expected_doc_ids),
                     "keywords": list(s.keywords)} for s in c.eval_repo.samples()],
        "thresholds": c.regression.thresholds,
        "metrics": c.metrics.snapshot(),
    }


@router.get("/metrics/prometheus", summary="Prometheus 抓取文本", response_class=PlainTextResponse)
def prometheus(request: Request):
    return PlainTextResponse(_container(request).ctx.metrics.render_prometheus())


@router.post("/compliance/scan", summary="Listing 合规扫描与自动改写（真实执行）")
def compliance_scan(payload: ComplianceScanRequest, request: Request):
    return _container(request).compliance.execute(payload.text)


@router.get("/business", summary="业务效果指标：合规通过率 / 文案采用率 / ACoS 改善")
def business(request: Request):
    return _container(request).business.execute()


@router.post("/listings/generate", summary="LLM 真实生成商品标题与五点描述并合规扫描")
def generate_listing(payload: ListingGenerateRequest, request: Request):
    try:
        return _container(request).listing.execute(ListingGenerateCommand(
            query=payload.query, session_id=payload.session_id,
            product_hint=payload.product_hint, tone=payload.tone,
            target_audience=payload.target_audience, auto_approve=payload.auto_approve,
            tenant_id=_tenant(request),
        ))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/approvals", summary="人工审批队列")
def approvals(request: Request):
    return {"items": _container(request).approval.list(_tenant(request))}


@router.post("/approvals/{approval_id}/decide", summary="人工审批：通过或驳回并恢复 LangGraph")
def decide_approval(approval_id: str, payload: ApprovalDecideRequest, request: Request):
    try:
        return _container(request).approval.decide(ApprovalDecideCommand(
            approval_id=approval_id, approved=payload.approved,
            decided_by=payload.decided_by, note=payload.note,
            tenant_id=_tenant(request),
        ))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/business-data/{entity}", summary="业务数据查询：商品/Listing/广告/订单/FBA 库存")
def business_data(entity: str, request: Request, limit: int = 100):
    try:
        return _container(request).business_data.list(entity, limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/analytics", summary="运营数据分析：GMV、ACoS、CTR、FBA 库存")
def analytics(request: Request):
    return _container(request).business_data.analytics()


@router.post("/data/sync/{entity}", summary="SP-API 数据同步，无凭证时回退离线数据集")
def sync_data(entity: str, request: Request, payload: dict[str, Any] | None = None):
    try:
        return _container(request).data_sync.execute(entity, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/tasks/{name}", summary="异步任务入口：Celery 或同步降级")
def dispatch_task(name: str, payload: dict[str, Any], request: Request):
    try:
        return _container(request).ctx.tasks.delay(name, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/retrieval/evaluate", summary="运行检索评测集并输出 Recall@K / MRR / Faithfulness")
def evaluate_retrieval(request: Request, k: int = 5):
    return _container(request).retrieval_eval.execute(k)


@router.get("/health", summary="健康检查")
def health(request: Request):
    c = _container(request).ctx
    return {"status": "ok", "service": c.settings.app_name,
            "version": c.settings.app_version,
            "documents": len(c.vector_store.all()),
            "vector_version": c.vector_store.version,
            "llm_provider": c.settings.llm_provider,
            "llm_model": c.llm.model,
            "agent_orchestrator": "langgraph",
            "state_store": "sqlite",
            "intent_provider": getattr(c.classifier, "provider", "proxy"),
            "retrieval_providers": c.providers}
