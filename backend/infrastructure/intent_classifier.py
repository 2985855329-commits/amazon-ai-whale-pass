"""意图分类适配器：亚马逊运营多标签分类头的本地可运行实现。

真实部署时把 ``_logits`` 换成 transformers / ONNX 推理输出即可，
端口 ``IIntentClassifier`` 与置信度阈值策略保持不变。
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
    I.LISTING_GENERATION: {
        "listing": 1.9, "标题": 1.8, "五点": 1.9, "a+": 1.8, "文案": 1.7,
        "描述": 1.4, "卖点": 1.5, "撰写": 1.5, "生成": 1.2, "写": 1.0,
    },
    I.KEYWORD_MINING: {
        "关键词": 1.9, "埋词": 1.8, "搜索词": 1.8, "长尾": 1.7, "词库": 1.6,
        "keyword": 1.8, "search term": 1.7, "挖掘": 1.5, "拓词": 1.6, "词根": 1.4,
    },
    I.COMPLIANCE_CHECK: {
        "合规": 1.8, "禁词": 1.9, "违规": 1.8, "侵权": 1.8, "夸大": 1.8,
        "best": 1.6, "no.1": 1.6, "检测": 1.4, "校验": 1.5, "风险词": 1.7,
    },
    I.REVIEW_INSIGHT: {
        "差评": 1.9, "评论": 1.8, "review": 1.8, "情感": 1.7, "qa": 1.6,
        "痛点": 1.6, "退货原因": 1.7, "反馈": 1.3, "抱怨": 1.5, "投诉评价": 1.7,
    },
    I.BUYER_MESSAGE: {
        "买家消息": 1.9, "回复": 1.6, "站内信": 1.9, "message": 1.8,
        "客户问": 1.5, "咨询": 1.3, "退货": 1.4, "换货": 1.4, "话术": 1.5,
    },
    I.AD_OPTIMIZATION: {
        "广告": 1.8, "acos": 1.9, "竞价": 1.8, "cpc": 1.8, "否定词": 1.9,
        "广告位": 1.6, "sp": 1.5, "投放": 1.6, "预算": 1.4, "roas": 1.7,
    },
    I.COMPETITOR_ANALYSIS: {
        "竞品": 1.9, "对手": 1.7, "竞对": 1.8, "对比": 1.5, "asin": 1.6,
        "差异化": 1.7, "竞品评论": 1.9, "市场": 1.2, "榜单": 1.4, "bsr": 1.5,
    },
    I.POLICY_QA: {
        "政策": 1.8, "规则": 1.6, "类目": 1.7, "图片规范": 1.9,
        "账号": 1.6, "审核": 1.5, "fba": 1.7, "持仓": 1.4, "要求": 1.1, "规范": 1.5,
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
