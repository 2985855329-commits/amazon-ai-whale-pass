"""HTTP 请求契约（Pydantic v2）。响应统一为 dict，由应用层 DTO 转换。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, description="运营问题，支持多意图并发")
    session_id: str = Field(default="", description="会话 ID，为空时自动创建")
    idempotency_key: str = Field(default="", description="Webhook 幂等键")
    use_cache: bool = Field(default=True, description="是否启用 AI 多级缓存")


class FeedbackRequest(BaseModel):
    session_id: str = ""
    query: str
    answer: str = ""
    feedback_type: str = Field(default="negative",
                              description="negative | correction | human_fix")
    expected_answer: str = ""
    expected_doc_ids: list[str] = Field(default_factory=list)
    negative_doc_ids: list[str] = Field(default_factory=list)
    intent_hint: str = ""


class ComplianceScanRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000,
                      description="待扫描的 Listing 标题、五点或 A+ 文本")


class ListingGenerateRequest(BaseModel):
    query: str = Field(default="", max_length=1000, description="商品描述或创作需求")
    session_id: str = ""
    product_hint: str = Field(default="", max_length=300, description="ASIN 或商品名，优先用于商品快照查询")
    tone: str = Field(default="professional", description="文案语气")
    target_audience: str = Field(default="", description="目标人群")
    auto_approve: bool = Field(default=False, description="命中高风险时是否自动批准（仅演示）")


class ApprovalDecideRequest(BaseModel):
    approval_id: str = Field(min_length=1)
    approved: bool
    decided_by: str = "human"
    note: str = ""
