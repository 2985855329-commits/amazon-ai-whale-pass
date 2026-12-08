"""意图标签单一事实来源（Single Source of Truth）。

顺序必须与 ``backend/domain/intent.py`` 的 ``IntentType`` 一致：
模型输出 logits 的下标、评测报告、阈值文件三者都依赖这个顺序。
``tests/test_training_framework.py`` 会在导入后端时自动校验一致性。
"""
from __future__ import annotations

INTENT_LABELS: tuple[str, ...] = (
    "listing_optimization",
    "keyword_mining",
    "compliance_check",
    "order_fulfillment",
    "inventory_replenishment",
    "ad_optimization",
    "review_insight",
    "buyer_after_sales",
)

# 中文名与标注要点：标注同学按「一句 query 命中哪些意图」打多标签
INTENT_GUIDE: dict[str, dict[str, str]] = {
    "listing_optimization": {
        "label": "Listing 优化",
        "guide": "要写/改标题、五点、A+ 或卖点文案，压缩字数、换语气、换受众",
    },
    "keyword_mining": {
        "label": "关键词挖掘",
        "guide": "要拓词、埋词、搜索词报告、长尾词、词根、Search Terms",
    },
    "compliance_check": {
        "label": "商品合规",
        "guide": "查禁词、夸大宣传、侵权、类目限制、会被下架的表达",
    },
    "order_fulfillment": {
        "label": "订单履约",
        "guide": "订单状态、发货、物流轨迹、签收、迟发、取消订单、异常件",
    },
    "inventory_replenishment": {
        "label": "库存补货",
        "guide": "FBA 库存、断货、可售天数、安全库存、在途、补货点、补货单",
    },
    "ad_optimization": {
        "label": "广告分析",
        "guide": "ACoS 诊断、竞价调整、否定词、预算分配、广告位、ROAS",
    },
    "review_insight": {
        "label": "评论分析",
        "guide": "差评归因、情感极性、痛点聚类、QA 素材提炼",
    },
    "buyer_after_sales": {
        "label": "买家售后",
        "guide": "回复站内信、退货换货退款、补发、投诉、催物流、话术与时效",
    },
}

# 多标签允许同句命中多个意图（例："把标题改得合规一点" → listing + compliance）
LABEL_TO_INDEX: dict[str, int] = {label: i for i, label in enumerate(INTENT_LABELS)}


def labels_to_vector(labels: list[str]) -> list[float]:
    """把标签集合转成多标签 one-hot 向量。"""
    vector = [0.0] * len(INTENT_LABELS)
    for label in labels:
        vector[LABEL_TO_INDEX[label]] = 1.0
    return vector


def vector_to_labels(vector: list[float], threshold: float = 0.5) -> list[str]:
    return [INTENT_LABELS[i] for i, v in enumerate(vector) if v >= threshold]
