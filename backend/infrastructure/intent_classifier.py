"""意图分类适配器：亚马逊运营多标签分类头的本地可运行实现。

``FineTunedBertIntentClassifier`` 是零依赖的词典代理头（默认路径，可复现）；
真实部署用 ``build_intent_classifier`` 切换为 ``training`` 产出的 BERT/ONNX 权重，
端口 ``IIntentClassifier`` 与置信度阈值策略保持不变，缺失依赖自动回落。
支持 Badcase 纠偏样本的增量热更新（无需全量重训）。
"""
from __future__ import annotations

import math
import re
import time

from ..domain.intent import IIntentClassifier, INTENT_META, IntentPrediction, IntentScore, IntentType
from ..domain.shared import Confidence

I = IntentType

# 业务词典即「微调语料」的显式化表达：命中词 -> 分类头权重
LEXICON: dict[IntentType, dict[str, float]] = {
    I.LISTING_OPTIMIZATION: {
        "listing": 1.9, "标题": 1.8, "五点": 1.9, "a+": 1.8, "文案": 1.7,
        "优化": 1.5, "改稿": 1.6, "压缩": 1.4, "重写": 1.5, "润色": 1.5,
        "描述": 1.4, "卖点": 1.5, "撰写": 1.5, "生成": 1.0, "写": 0.8,
    },
    I.KEYWORD_MINING: {
        "关键词": 1.9, "埋词": 1.8, "搜索词": 1.8, "长尾": 1.7, "词库": 1.6,
        "keyword": 1.8, "search term": 1.7, "挖掘": 1.5, "拓词": 1.6, "词根": 1.4,
    },
    I.COMPLIANCE_CHECK: {
        "合规": 1.8, "禁词": 1.9, "违规": 1.8, "侵权": 1.8, "夸大": 1.8,
        "best": 1.6, "no.1": 1.6, "检测": 1.4, "校验": 1.5, "风险词": 1.7,
        "下架": 1.2, "类目规则": 1.3,
    },
    I.ORDER_FULFILLMENT: {
        "订单": 1.9, "发货": 1.9, "物流": 1.8, "配送": 1.7, "签收": 1.8,
        "追踪": 1.7, "轨迹": 1.8, "迟发": 1.9, "逾期": 1.7, "取消订单": 1.9,
        "运单": 1.7, "承运商": 1.6, "履约": 1.8, "异常件": 1.7,
    },
    I.INVENTORY_REPLENISHMENT: {
        "库存": 1.9, "补货": 1.9, "断货": 1.9, "可售": 1.7, "在途": 1.7,
        "周转": 1.6, "安全库存": 1.9, "fba": 1.5, "入仓": 1.6, "补货点": 1.9,
        "库存天数": 1.8, "仓储费": 1.3,
    },
    I.AD_OPTIMIZATION: {
        "广告": 1.8, "acos": 1.9, "竞价": 1.8, "cpc": 1.8, "否定词": 1.9,
        "广告位": 1.6, "sp": 1.5, "投放": 1.6, "预算": 1.3, "roas": 1.7,
    },
    I.REVIEW_INSIGHT: {
        "差评": 1.9, "评论": 1.8, "review": 1.8, "情感": 1.7, "qa": 1.6,
        "痛点": 1.6, "反馈": 1.2, "抱怨": 1.5, "投诉评价": 1.7,
    },
    I.BUYER_AFTER_SALES: {
        "售后": 1.9, "退款": 1.8, "退货": 1.7, "换货": 1.7, "补发": 1.8,
        "买家消息": 1.8, "站内信": 1.8, "message": 1.7, "客户问": 1.5,
        "咨询": 1.2, "话术": 1.5, "催物流": 1.5,
    },
}

# 无命中时的先验偏置，使未命中意图落在低置信区间
_BASE_LOGIT = -1.2


class FineTunedBertIntentClassifier(IIntentClassifier):
    """多标签 sigmoid 分类头：允许一次请求同时命中多个业务意图。"""

    model_version = "amazon-ops-multi-label-ft-v1"

    def __init__(self) -> None:
        self._corrections: dict[str, tuple[IntentType, float]] = {}
        self.lexicon_version = 1

    def _logits(self, text: str, context: str) -> dict[IntentType, float]:
        lowered = text.lower()
        result: dict[IntentType, float] = {}
        for intent, keywords in LEXICON.items():
            hits = [w for kw, w in keywords.items() if kw.lower() in lowered]
            # 历史会话作为弱特征，权重 0.35，辅助多轮指代消解
            context_hits = [w for kw, w in keywords.items() if context and kw.lower() in context.lower()]
            context_bonus = min(0.5, 0.15 * sum(sorted(context_hits, reverse=True)[:2]))
            logit = (_BASE_LOGIT + sum(hits) + 0.22 * max(0, len(hits) - 1)
                     + context_bonus)
            for term, (target, weight) in self._corrections.items():
                if target == intent and term in lowered:
                    logit += weight
            result[intent] = logit
        return result

    def classify(self, query: str, context: str = "") -> IntentPrediction:
        started = time.perf_counter()
        logits = self._logits(query, context)
        scores = [
            IntentScore(intent, Confidence(1.0 / (1.0 + math.exp(-logit))))
            for intent, logit in logits.items()
        ]
        scores.sort(key=lambda s: (-s.value, s.intent.value))
        return IntentPrediction(
            query=query, scores=scores, model_version=self.model_version,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def add_correction(self, text: str, intent: IntentType, weight: float = 1.0) -> None:
        """纠偏回流：抽取纠错样本中的显著中文片段，作为增量特征热更新。"""
        fragments = re.findall(r"[\u4e00-\u9fff]{2,4}", text)
        for frag in list(dict.fromkeys(fragments))[:4]:
            self._corrections[frag] = (intent, 0.85 * weight)
        self.lexicon_version += 1

    def intent_labels(self) -> list[dict]:
        return [
            {"intent": intent.value, "label": meta.label, "short": meta.short,
             "collection": meta.collection, "color": meta.color,
             "description": meta.description, "slo_ms": meta.slo_ms,
             "agents": list(meta.agents)}
            for intent, meta in INTENT_META.items()
        ]


def build_intent_classifier(settings) -> tuple[IIntentClassifier, str]:
    """按配置装配意图分类头，返回 ``(分类器, provider 名称)``。

    provider 会写进 health 的 ``providers.intent``，便于确认线上到底跑的哪个头：
    ``proxy`` 词典代理 / ``bert`` 真实权重 / ``bert-fallback`` 加载失败已降级。
    """
    provider = getattr(settings, "intent_provider", "proxy").lower()
    model_path = getattr(settings, "intent_model_path", "")
    if provider.startswith("bert") and model_path:
        from .bert_intent import BertIntentClassifier, bert_ready

        if bert_ready(model_path):
            classifier = BertIntentClassifier(
                model_path,
                thresholds_path=getattr(settings, "intent_thresholds_path", ""),
                device=getattr(settings, "intent_device", "cpu"),
                max_length=getattr(settings, "intent_max_length", 128),
            )
            return classifier, "bert"
        print(f"[WARN] INTENT_PROVIDER=bert 但 {model_path} 不可用，回落词典代理头")
    return FineTunedBertIntentClassifier(), "proxy"
