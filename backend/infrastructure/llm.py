"""大模型推理适配器：OpenAI 兼容 /chat/completions 的本地可运行代理。

真实部署把 ``generate`` 换成 vLLM / OpenAI Compatible 调用即可（见 llm_remote.py）；
此处用「证据约束模板」生成答案，保证 Faithfulness 可度量、无外部依赖可复现。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..domain.intent import INTENT_META, IntentType
from ..domain.knowledge import RetrievedDocument
from ..domain.shared import token_estimate

I = IntentType

PLAYBOOK: dict[IntentType, dict[str, object]] = {
    I.LISTING_OPTIMIZATION: {
        "conclusion": "Listing 采用「品牌 + 核心词 + 关键属性 + 场景」结构，标题控制在 80 字符内，五点按卖点—材质—场景—规格—售后组织，A+ 使用参数与场景模块。",
        "steps": ("标题核心词前置，禁止重复堆词与主观评价词（best / No.1）",
                  "五点每点 100-200 字符，首点突出核心差异点，不写价格与促销",
                  "A+ 图文模块绑定证据出处，认证与功效宣称须有凭证"),
        "risk": "生成文案须经禁词与侵权校验后才可上架；涉及医疗功效与认证标识需人工复核。",
    },
    I.KEYWORD_MINING: {
        "conclusion": "关键词分大词、长尾词、场景词三层，埋词优先级为标题 > 五点 > Search Terms > A+；Search Terms 不超过 250 bytes 且不与标题重复。",
        "steps": ("从 ABA 报告、搜索词报告、竞品 Listing 与评论 Q&A 汇总词源",
                  "按搜索量 × 相关性 × 竞争度筛选，长尾词优先布局场景与属性组合",
                  "高转化搜索词回流至手动精准广告并同步补充 Listing 埋词"),
        "risk": "禁止写入竞品品牌词与标点分隔；类目节点错放会导致降权，须人工确认。",
    },
    I.COMPLIANCE_CHECK: {
        "conclusion": "合规校验覆盖绝对化用语、医疗功效、促销诱导、平台背书与侵权词五类；命中即拦截并给出可替换表述。",
        "steps": ("用 DFA 禁词库扫描标题、五点与 A+ 文本，输出命中词与上下文",
                  "对疑似商标、专利、版权风险词生成风险等级与证据链",
                  "按替换建议改写后二次校验，保留改写前后对照供审计"),
        "risk": "侵权判定涉及法务边界，命中高风险必须转人工复核，不得自动放行。",
    },
    I.REVIEW_INSIGHT: {
        "conclusion": "评论按情感极性 × 主题二维标注，按「影响面 × 严重度」排序输出 Top 5 痛点，并映射到产品改进与 Listing 文案切入点。",
        "steps": ("抓取 1-4 星评论，抽取高频痛点词与出现次数",
                  "按质量、尺寸、物流、包装、说明书、售后六类主题聚类",
                  "同一痛点 30 日新增超 10 条触发产品迭代工单"),
        "risk": "差评回复禁止要求改评或提供补偿换好评；不得泄露买家个人信息。",
    },
    I.BUYER_AFTER_SALES: {
        "conclusion": "买家售后按确认诉求 → 核对订单 → 给出方案 → 明确时效 → 跟进闭环组织，首响不超过 24 小时（Prime 12 小时）。",
        "steps": ("识别消息意图（咨询/退货/换货/投诉）并引用对应平台政策口径",
                  "核对订单与物流状态后给出可执行方案与时间节点",
                  "退款与补发动作留存审批记录，负反馈回流 Badcase 池"),
        "risk": "禁止引导站外交易、索要评价修改或承诺未经确认的赔付金额。",
    },
    I.AD_OPTIMIZATION: {
        "conclusion": "ACoS 高于毛利率阈值的词降价 10-20%，低于阈值且转化稳定的词提价 10-15%；单次预算变动不超过 20% 以免触发学习期重置。",
        "steps": ("按曝光、点击、订单、ACoS 四维诊断漏斗瓶颈",
                  "从搜索词报告提取无订单高花费词加入精准否定，高转化词升级手动精准",
                  "否定词添加后 48 小时复核曝光变化，避免误杀高潜词"),
        "risk": "竞价与预算调整须记录调价前后指标，低样本量下不得频繁改动。",
    },
    I.ORDER_FULFILLMENT: {
        "conclusion": "订单履约按 Pending → Unshipped → Shipped → Delivered 状态流转，迟发率红线 4%、取消率 2.5%、有效追踪率 95%；轨迹停滞超 72 小时按异常件升级。",
        "steps": ("核对订单状态与承运商轨迹，确认是否已发货并上传有效追踪号",
                  "异常件先向承运商开查并同步买家进度，不承诺未确认送达时间",
                  "丢件确认后走补发或退款审批，批量异常按承运商维度复盘"),
        "risk": "赔付金额、退款与补发操作须人工审批留痕，不得未经核实即承诺补偿。",
    },
    I.INVENTORY_REPLENISHMENT: {
        "conclusion": "补货点 = 日均销量 ×（采购提前期 + 入仓缓冲）+ 安全库存；可售天数低于提前期 + 7 天触发断货预警，在途库存须计入可用预测。",
        "steps": ("按 SKU 核算销量、可售天数、在途与预留库存，识别断货风险",
                  "生成补货单（SKU、数量、预计到仓日、责任方），超阈值金额走审批",
                  "到仓后 48 小时复核销量恢复与广告投放节奏"),
        "risk": "旺季安全库存与长期滞销 SKU 需分别处理，仓储费与库龄附加费纳入决策。",
    },
}


@dataclass
class GenerationRequest:
    query: str
    intents: tuple[IntentType, ...]
    evidence: list[RetrievedDocument] = field(default_factory=list)
    agent_sections: list[tuple[str, str]] = field(default_factory=list)
    strategy: str = "single"
    session_context: str = ""
    confidence: float = 0.8


@dataclass
class GenerationResult:
    answer: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    finish_reason: str = "stop"
    tool_calls: list[dict] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LocalQwenAdapter:
    """vLLM 推理服务的本地代理，输出结构化的、证据可追溯的运营结论。"""

    model = "Qwen3-14B / vLLM (local-proxy)"

    def generate(self, req: GenerationRequest, tools: list[dict] | None = None,
                 tool_choice: str = "auto", messages: list[dict] | None = None) -> GenerationResult:
        has_tool_result = any((m or {}).get("role") == "tool" for m in (messages or []))
        if tools and not has_tool_result:
            from .function_calling import local_tool_plan

            calls = local_tool_plan(req.query, tools, tool_choice)
            if calls:
                return GenerationResult(
                    answer="",
                    prompt_tokens=token_estimate(req.query),
                    completion_tokens=0,
                    model=self.model,
                    finish_reason="tool_calls",
                    tool_calls=calls,
                )
        primary = req.intents[0] if req.intents else I.LISTING_OPTIMIZATION
        playbook = PLAYBOOK[primary]
        labels = "、".join(INTENT_META[i].label for i in req.intents)

        lines = [f"**结论速览**（识别意图：{labels}）", playbook["conclusion"]]
        if len(req.intents) > 1:
            extra = PLAYBOOK.get(req.intents[1])
            if extra:
                lines.append(f"并发意图补充（{INTENT_META[req.intents[1]].label}）：{extra['conclusion']}")

        lines.append("\n**依据与口径**")
        if req.evidence:
            for i, item in enumerate(req.evidence[:4]):
                sentence = "。".join(item.doc.content.split("。")[:2])[:104]
                lines.append(f"[{i + 1}] {item.doc.title}（{item.doc.source}，{item.doc.updated_at}）：{sentence}。")
        else:
            lines.append("本轮未召回足量知识片段，以下建议按保守口径给出，执行前请人工复核。")

        lines.append("\n**处置建议**")
        for i, step in enumerate(playbook["steps"], 1):
            lines.append(f"{i}. {step}")

        if req.agent_sections:
            lines.append("\n**Agent 协同结论**")
            for label, text in req.agent_sections[:3]:
                lines.append(f"- {label}：{text}")

        lines.append("\n**风险与人工审批**")
        lines.append(str(playbook["risk"]))
        lines.append(f"本轮检索策略 `{req.strategy}`，采纳 {len(req.evidence)} 条证据，"
                     f"综合置信度 {req.confidence:.2f}；政策与费率口径以所引文档生效日期为准。")

        answer = "\n".join(lines)
        prompt = req.query + req.session_context + "\n".join(e.doc.content for e in req.evidence)
        prompt += "\n".join(text for _, text in req.agent_sections)
        return GenerationResult(
            answer=answer,
            prompt_tokens=token_estimate(prompt),
            completion_tokens=token_estimate(answer),
            model=self.model,
        )
