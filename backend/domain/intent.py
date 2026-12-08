"""限界上下文：多意图分流（亚马逊运营业务域）。

实体：IntentPrediction（一次分类聚合结果）
领域服务：IntentRoutingPolicy（置信度阈值 + 动态路由约束检索入口）
端口：IIntentClassifier（意图分类头，由基础设施层实现）

业务意图覆盖：Listing 优化、关键词挖掘、商品合规、订单履约、库存补货、
广告分析、评论分析、买家售后。意图枚举顺序即训练标签顺序，改动需同步重训。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

from .shared import Confidence


class IntentType(str, Enum):
    LISTING_OPTIMIZATION = "listing_optimization"
    KEYWORD_MINING = "keyword_mining"
    COMPLIANCE_CHECK = "compliance_check"
    ORDER_FULFILLMENT = "order_fulfillment"
    INVENTORY_REPLENISHMENT = "inventory_replenishment"
    AD_OPTIMIZATION = "ad_optimization"
    REVIEW_INSIGHT = "review_insight"
    BUYER_AFTER_SALES = "buyer_after_sales"


@dataclass(frozen=True)
class IntentMeta:
    label: str
    short: str
    collection: str
    agents: tuple[str, ...]
    color: str
    description: str
    slo_ms: int


INTENT_META: dict[IntentType, IntentMeta] = {
    IntentType.LISTING_OPTIMIZATION: IntentMeta(
        "Listing 优化", "Listing", "listing_playbook", ("warehouse", "coordinator"),
        "#6366f1", "标题、五点、A+ 文案优化与关键词埋点、证据绑定", 1200,
    ),
    IntentType.KEYWORD_MINING: IntentMeta(
        "关键词挖掘", "关键词", "keyword_corpus", ("settlement", "coordinator"),
        "#0ea5e9", "核心词、长尾词、搜索词报告与埋词布局建议", 900,
    ),
    IntentType.COMPLIANCE_CHECK: IntentMeta(
        "商品合规", "合规", "compliance_rules", ("risk", "coordinator"),
        "#f59e0b", "禁词、夸大宣传、侵权与类目违规拦截", 800,
    ),
    IntentType.ORDER_FULFILLMENT: IntentMeta(
        "订单履约", "履约", "order_fulfillment_sop", ("inventory", "service", "coordinator"),
        "#22c55e", "订单状态、发货时效、物流追踪与异常件处置", 1000,
    ),
    IntentType.INVENTORY_REPLENISHMENT: IntentMeta(
        "库存补货", "补货", "inventory_replenishment_rules", ("inventory", "coordinator"),
        "#eab308", "FBA 库存健康、断货预警、补货点与在途管理", 900,
    ),
    IntentType.AD_OPTIMIZATION: IntentMeta(
        "广告分析", "广告", "ad_strategy", ("settlement", "risk"),
        "#ef4444", "ACoS 诊断、竞价调整、否定关键词与预算分析", 1300,
    ),
    IntentType.REVIEW_INSIGHT: IntentMeta(
        "评论分析", "评论", "review_insights", ("service", "risk"),
        "#8b5cf6", "差评归因、情感极性、QA 痛点与素材提炼", 1100,
    ),
    IntentType.BUYER_AFTER_SALES: IntentMeta(
        "买家售后", "售后", "message_sop", ("service", "inventory", "coordinator"),
        "#14b8a6", "买家咨询、退换货、投诉与售后合规话术", 700,
    ),
}


@dataclass(frozen=True)
class IntentScore:
    intent: IntentType
    confidence: Confidence

    @property
    def label(self) -> str:
        return INTENT_META[self.intent].label

    @property
    def value(self) -> float:
        return self.confidence.value


@dataclass
class IntentPrediction:
    """意图识别聚合：保留全量分布，支持多意图并发。"""
    query: str
    scores: list[IntentScore] = field(default_factory=list)
    model_version: str = "intent-ft-v1"
    latency_ms: float = 0.0

    @property
    def primary(self) -> IntentScore:
        return self.scores[0] if self.scores else IntentScore(
            IntentType.LISTING_OPTIMIZATION, Confidence(0.0)
        )

    def distribution(self) -> list[dict]:
        return [
            {"intent": s.intent.value, "label": s.label, "score": round(s.value, 4),
             "color": INTENT_META[s.intent].color}
            for s in self.scores
        ]

    def top(self, threshold: float, max_n: int = 3, delta: float = 0.28) -> list[IntentScore]:
        """取主意图 + 与主意图分差在 delta 内的并发意图。"""
        if not self.scores:
            return []
        head = self.scores[0]
        if head.value < threshold:
            return []
        picked = [head]
        for s in self.scores[1:]:
            if len(picked) >= max_n:
                break
            if s.value >= threshold and head.value - s.value <= delta:
                picked.append(s)
        return picked


@dataclass(frozen=True)
class RouteDecision:
    """动态路由决策：约束检索入口、Agent 集合与控制流策略。"""
    strategy: str  # single | parallel | broad | clarify
    intents: tuple[IntentType, ...]
    collections: tuple[str, ...]
    agents: tuple[str, ...]
    needs_clarification: bool
    reason: str

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "intents": [i.value for i in self.intents],
            "labels": [INTENT_META[i].label for i in self.intents],
            "collections": list(self.collections),
            "agents": list(self.agents),
            "needs_clarification": self.needs_clarification,
            "reason": self.reason,
        }


@runtime_checkable
class IIntentClassifier(Protocol):
    """端口：意图分类头；支持增量样本热更新。"""

    model_version: str

    def classify(self, query: str, context: str = "") -> IntentPrediction: ...

    def add_correction(self, text: str, intent: IntentType, weight: float = 1.0) -> None: ...


class IntentRoutingPolicy:
    """置信度阈值 + 动态路由：避免低置信查询触发无效检索开销。"""

    def __init__(self, high: float, accept: float, delta: float, max_n: int) -> None:
        self.high = high
        self.accept = accept
        self.delta = delta
        self.max_n = max_n

    def decide(self, prediction: IntentPrediction) -> RouteDecision:
        head = prediction.primary
        selected = prediction.top(self.accept, self.max_n, self.delta)

        if head.value < self.accept:
            all_types = tuple(INTENT_META.keys())
            return RouteDecision(
                "clarify", all_types[:2],
                tuple(sorted({m.collection for m in INTENT_META.values()}))[:4],
                ("coordinator",), True,
                f"主意图置信度 {head.value:.2f} 低于准入阈值 {self.accept:.2f}，"
                "走广度召回并向用户确认意图，避免无效精排开销。",
            )

        if len(selected) > 1:
            strategy = "parallel"
            reason = (f"识别到 {len(selected)} 个并发意图（{'、'.join(s.label for s in selected)}），"
                      "按意图并行分发检索入口与专业 Agent。")
        elif head.value >= self.high:
            strategy = "single"
            reason = (f"主意图 {head.label} 置信度 {head.value:.2f} ≥ {self.high:.2f}，"
                      "单路精确路由，锁定专属知识集合。")
        else:
            strategy = "broad"
            reason = (f"主意图置信度 {head.value:.2f} 处于灰度区间，"
                      "启用多路召回 + RRF 融合兜底。")

        intents = tuple(s.intent for s in selected) or (head.intent,)
        collections = tuple(dict.fromkeys(INTENT_META[i].collection for i in intents))
        agents = tuple(dict.fromkeys(a for i in intents for a in INTENT_META[i].agents))
        return RouteDecision(strategy, intents, collections, agents, False, reason)
