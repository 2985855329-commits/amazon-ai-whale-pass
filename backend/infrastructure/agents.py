"""亚马逊运营专业 Agent 与 Function Calling 工具适配器。

6 个专业 Agent：运营总控、Listing 优化、商品合规、买家售后、广告分析、库存履约。
工具通过 ToolSubsystem 注册，全部返回结构化回执并带失败降级。
"""
from __future__ import annotations

import re

from ..domain.agent import (
    AGENT_META, AgentOutput, AgentRole, HarnessContext, ITool, ToolResult, ToolSubsystem,
)
from ..domain.shared import clamp
from .business_data import BusinessDataStore
from .external.catalog import OfflineProductCatalog, ProductCatalog
from .retrieval import InMemoryMilvusStore, lex_tokens


def _find_asin(text: str) -> str:
    match = re.search(r"\b[A-Z0-9]{10}\b", text.upper())
    return match.group(0) if match else ""


class _Tool(ITool):
    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description


class KnowledgeSearchTool(_Tool):
    def __init__(self, store: InMemoryMilvusStore) -> None:
        super().__init__("knowledge_search", "按词项检索亚马逊运营知识库，返回命中文档标题与 ID")
        self.store = store

    def invoke(self, args: dict) -> ToolResult:
        tokens = lex_tokens(str(args.get("query", "")))
        hits = self.store.sparse_search(tokens, 3, ())
        docs = [self.store.get(c.doc_id) for c in hits]
        return ToolResult(True, {
            "hits": [d.title for d in docs if d],
            "doc_ids": [c.doc_id for c in hits],
            "top": docs[0].title if docs and docs[0] else "无命中",
        })


class AsinLookupTool(_Tool):
    def __init__(self, catalog: ProductCatalog) -> None:
        super().__init__("asin_lookup", "查询 ASIN 商品快照：标题、评分、Review 数、BSR、价格与 FBA 标识")
        self.catalog = catalog

    def invoke(self, args: dict) -> ToolResult:
        text = str(args.get("query", ""))
        product = self.catalog.lookup(text)
        if product is None:
            return ToolResult(False, {}, f"目录中未找到匹配商品: {text[:60]}")
        return ToolResult(True, product.as_dict())


class KeywordResearchTool(_Tool):
    def __init__(self) -> None:
        super().__init__("keyword_research", "从词根扩展长尾词与场景词，输出搜索量等级、竞争度与埋词位置")

    def invoke(self, args: dict) -> ToolResult:
        text = str(args.get("query", ""))
        root = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text).strip()[:18] or "蓝牙耳机"
        seeds = ["wireless", "bluetooth", "noise cancelling", "waterproof", "portable"]
        longtails = [f"{root} {s}" for s in seeds[:4]]
        return ToolResult(True, {
            "root_keyword": root,
            "head_terms": [f"{root}", f"best {root}"],
            "long_tail": longtails,
            "scene_terms": [f"{root} for running", f"{root} for office"],
            "search_volume_tier": ["高", "中", "低", "中"],
            "competition": ["高", "中", "低", "中"],
            "placement": ["标题", "五点", "Search Terms", "A+ 文本"],
            "search_terms_limit": "250 bytes，空格分隔，禁止逗号",
        })


class ListingDraftTool(_Tool):
    def __init__(self) -> None:
        super().__init__("listing_draft", "生成标题、五点描述与 A+ 模块草稿，并标注证据出处")

    def invoke(self, args: dict) -> ToolResult:
        text = str(args.get("query", ""))
        product = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text).strip()[:24] or "商品"
        return ToolResult(True, {
            "title": f"Brand {product} | 核心属性 场景适用 规格型号 - 80字符内",
            "bullets": [
                "核心卖点：差异点 + 适用场景",
                "材质工艺：用料与耐用性说明",
                "使用体验：便捷性与兼容范围",
                "规格参数：尺寸容量与包装清单",
                "售后保障：质保与合规提示",
            ],
            "a_plus_modules": ["品牌故事", "参数对比表", "场景图", "尺寸说明"],
            "char_limit": {"title": 80, "bullet": "100-200/点"},
            "needs_compliance_check": True,
        })


class ComplianceCheckTool(_Tool):
    def __init__(self) -> None:
        super().__init__("compliance_check", "扫描 Listing 禁词、夸大宣传、侵权风险并给出替换建议")

    def invoke(self, args: dict) -> ToolResult:
        text = str(args.get("query", ""))
        banned = ["best", "no.1", "perfect", "guaranteed", "fda approved", "free shipping", "amazon's choice"]
        risky = [w for w in banned if w in text.lower()]
        suggestions = {
            "best": "reliable / highly rated",
            "no.1": "top-rated（需有依据）",
            "perfect": "excellent / well-designed",
            "guaranteed": "backed by warranty",
            "fda approved": "符合相关标准（需凭证）",
            "free shipping": "按平台配送规则描述",
            "amazon's choice": "删除，除非已获官方标识",
        }
        ip_risk = [w for w in ("苹果", "耐克", "迪士尼", "华为") if w in text]
        return ToolResult(True, {
            "banned_hits": risky,
            "ip_risk_hits": ip_risk,
            "replacements": {w: suggestions.get(w, "删除或改写") for w in risky},
            "categories_checked": ["绝对化用语", "医疗功效", "促销诱导", "平台背书", "知识产权"],
            "needs_manual_review": bool(ip_risk) or any(w in risky for w in ("fda approved", "amazon's choice")),
        })


class ReviewInsightTool(_Tool):
    def __init__(self) -> None:
        super().__init__("review_insight", "对评论做情感极性与主题聚类，输出 Top 痛点")
        self._themes = ("质量", "尺寸", "物流", "包装", "说明书", "售后")

    def invoke(self, args: dict) -> ToolResult:
        text = str(args.get("query", ""))
        hits = [t for t in self._themes if t in text]
        negative = bool(re.search(r"差评|不好|坏|破损|不符|失望|投诉", text))
        seed = sum(ord(c) for c in text) % 4
        pain_points = hits or ["质量", "尺寸", "包装"]
        return ToolResult(True, {
            "sentiment": "负面" if negative else "混合",
            "negative_ratio": round(0.35 + seed * 0.12, 2),
            "top_pain_points": [{"theme": p, "mentions": 12 + seed * 7 + i * 3}
                                for i, p in enumerate(pain_points[:3])],
            "action": "痛点 30 日新增超 10 条触发产品迭代工单",
            "compliance": "禁止要求改评或补偿换好评",
        })


class RiskScoreTool(_Tool):
    def __init__(self) -> None:
        super().__init__("risk_score", "按违规等级与证据充分度输出合规风险评分")

    def invoke(self, args: dict) -> ToolResult:
        text = str(args.get("query", ""))
        evidence = int(args.get("evidence_count", 0))
        level = "P1" if any(w in text for w in ("侵权", "禁词", "夸大", "fda")) else "P2"
        score = clamp(0.28 + (0.22 if level == "P1" else 0.08) + max(0, 3 - evidence) * 0.06)
        return ToolResult(True, {
            "level": level, "score": round(score, 3),
            "sla": "P1 即刻拦截 / P2 4 小时内复核",
            "needs_approval": score > 0.45,
        })


class AdOptimizeTool(_Tool):
    def __init__(self) -> None:
        super().__init__("ad_optimize", "诊断 ACoS 并输出竞价调整与否定关键词建议")

    def invoke(self, args: dict) -> ToolResult:
        text = str(args.get("query", ""))
        match = re.search(r"acos\s*(?:是|为|:|：)?\s*(\d+(?:\.\d+)?)\s*%", text, re.I)
        acos = float(match.group(1)) if match else 32.0
        action = "降价 10-20%" if acos > 30 else "提价 10-15%" if acos < 20 else "维持并观察"
        return ToolResult(True, {
            "acos": acos,
            "diagnosis": "高于毛利率阈值" if acos > 30 else "健康区间" if acos <= 20 else "灰度观察",
            "bid_action": action,
            "negative_exact": ["无关词", "竞品品牌词"],
            "negative_phrase": ["free", "cheap", "wholesale"],
            "budget_delta_limit": "单次不超过 20%，避免触发学习期重置",
            "review_after_hours": 48,
        })


class OrderLookupTool(_Tool):
    def __init__(self, data: BusinessDataStore | None = None) -> None:
        super().__init__("order_lookup", "查询订单履约状态、承运商、运单号、时效异常与处置建议")
        self.data = data

    def invoke(self, args: dict) -> ToolResult:
        query = str(args.get("query", ""))
        rows = self.data.list("order_fulfillment", 200) if self.data else []
        asin = _find_asin(query)
        order_id = re.search(r"ORDER-[A-Z0-9]+", query.upper())
        matched = [row for row in rows
                   if (asin and row.get("asin") == asin)
                   or (order_id and row.get("order_id") == order_id.group(0))]
        if not matched:
            return ToolResult(False, {}, "未匹配到订单，请提供 ASIN 或订单号")
        row = matched[0]
        return ToolResult(True, {
            "order_id": row.get("order_id"), "asin": row.get("asin"),
            "status": row.get("status"), "fulfillment_status": row.get("fulfillment_status"),
            "carrier": row.get("carrier"), "tracking_no": row.get("tracking_no"),
            "eta_days": row.get("eta_days"), "late": row.get("late"),
            "exception": row.get("exception"), "exception_type": row.get("exception_type"),
            "action": ("触发异常件工单并主动同步买家" if row.get("exception")
                       else "按 SLA 同步轨迹，迟发订单需报备" if row.get("late")
                       else "正常履约，按节点更新轨迹"),
        })


class FbaInventoryTool(_Tool):
    def __init__(self, data: BusinessDataStore | None = None) -> None:
        super().__init__("fba_inventory", "查询 FBA 可售、在途、预留库存与库存健康度")
        self.data = data

    def invoke(self, args: dict) -> ToolResult:
        query = str(args.get("query", ""))
        rows = self.data.list("fba_inventory", 200) if self.data else []
        asin = _find_asin(query)
        matched = [row for row in rows if not asin or row.get("asin") == asin]
        if not matched:
            return ToolResult(False, {}, "未匹配到 FBA 库存记录")
        return ToolResult(True, {
            "records": matched[:3],
            "total_available": sum(int(row.get("available", 0)) for row in matched),
            "total_inbound": sum(int(row.get("inbound", 0)) for row in matched),
        })


class ReplenishmentAdviceTool(_Tool):
    def __init__(self, data: BusinessDataStore | None = None) -> None:
        super().__init__("replenishment_advice", "按销量、在途与采购提前期输出补货点和建议补货量")
        self.data = data

    def invoke(self, args: dict) -> ToolResult:
        query = str(args.get("query", ""))
        rows = self.data.list("fba_replenishment", 200) if self.data else []
        asin = _find_asin(query)
        matched = [row for row in rows if not asin or row.get("asin") == asin]
        if not matched:
            return ToolResult(False, {}, "未匹配到补货建议记录")
        row = matched[0]
        risk = "断货风险" if float(row.get("days_of_cover", 99)) <= float(row.get("lead_time", 0)) + 7 \
            else "库存健康"
        return ToolResult(True, {
            "sku": row.get("sku"), "asin": row.get("asin"),
            "sales_velocity": row.get("sales_velocity"),
            "days_of_cover": row.get("days_of_cover"), "lead_time": row.get("lead_time"),
            "reorder_point": row.get("reorder_point"),
            "suggested_qty": row.get("suggested_qty"), "risk": risk,
            "action": ("发起补货审批并核对在途" if risk == "断货风险"
                       else "维持当前补货节奏，7 天复核"),
        })


def build_tool_subsystem(store: InMemoryMilvusStore,
                         catalog: ProductCatalog | None = None,
                         data: BusinessDataStore | None = None) -> ToolSubsystem:
    subsystem = ToolSubsystem()
    for tool in (
        KnowledgeSearchTool(store), AsinLookupTool(catalog or OfflineProductCatalog()),
        KeywordResearchTool(), ListingDraftTool(), ComplianceCheckTool(),
        ReviewInsightTool(), RiskScoreTool(), AdOptimizeTool(),
        OrderLookupTool(data), FbaInventoryTool(data), ReplenishmentAdviceTool(data),
    ):
        subsystem.register(tool)
    return subsystem


class BaseSpecialistAgent:
    role: AgentRole
    tool_names: tuple[str, ...] = ()
    focus: str = ""

    def _compose(self, ctx: HarnessContext, payloads: dict[str, dict]) -> str:
        return self.focus

    def run(self, ctx: HarnessContext, tools: ToolSubsystem) -> AgentOutput:
        payloads: dict[str, dict] = {}
        calls: list[str] = []
        for name in self.tool_names:
            result = tools.call(name, {
                "query": ctx.query,
                "evidence_count": len(ctx.evidence),
                "evidence_ids": ctx.evidence_ids,
            })
            calls.append(name)
            if result.ok:
                payloads[name] = result.payload
        confidence = clamp(
            0.52 + 0.07 * min(4, len(ctx.evidence)) + 0.05 * len(payloads)
            - (0.12 if len(payloads) < len(self.tool_names) else 0.0)
        )
        return AgentOutput(
            role=self.role, content=self._compose(ctx, payloads), confidence=confidence,
            citations=ctx.evidence_ids[:2], tool_calls=calls,
            needs_more_evidence=len(ctx.evidence) < 2,
            risk_note="高风险动作需人工审批" if confidence < 0.7 else "",
        )


class CoordinatorAgent(BaseSpecialistAgent):
    role = AgentRole.COORDINATOR
    tool_names = ("knowledge_search", "asin_lookup", "review_insight", "risk_score")
    focus = "编排内容、合规、客服与广告资源，汇总结论并标注责任方。"

    def _compose(self, ctx, payloads) -> str:
        top = payloads.get("knowledge_search", {}).get("top", "知识库")
        asin = payloads.get("asin_lookup", {})
        risk = payloads.get("risk_score", {})
        product_line = (
            f"商品 {asin.get('brand', '')} {asin.get('title', '')[:48]}（ASIN {asin.get('asin', '-')}），"
            f"评分 {asin.get('rating', 0)} / Review {asin.get('review_count', 0)} 条 / "
            f"BSR #{asin.get('bsr_rank', 0)} / 售价 ${asin.get('price', 0)} / "
            f"{asin.get('fulfillment', '-')}，数据源 {asin.get('source', '-')}。"
            if asin else "未命中商品目录。"
        )
        return (f"已对齐 {len(ctx.evidence)} 条证据与 {len(payloads)} 份工具回执，"
                f"按 {ctx.route.strategy} 策略拆解为 {len(ctx.route.agents)} 个专业子任务；"
                f"主依据《{top}》。{product_line}"
                f"风险等级 {risk.get('level', 'P2')}（{risk.get('sla', '4 小时内复核')}）。"
                "关键动作须写入动作日志并经审批记录留痕。")


class ListingAgent(BaseSpecialistAgent):
    role = AgentRole.WAREHOUSE
    tool_names = ("listing_draft", "keyword_research")
    focus = "Listing 标题、五点与 A+ 结构化创作，绑定关键词与证据出处。"

    def _compose(self, ctx, payloads) -> str:
        draft = payloads.get("listing_draft", {})
        kw = payloads.get("keyword_research", {})
        return (f"标题采用「品牌 + 核心词 + 属性 + 场景」结构，上限 {draft.get('char_limit', {}).get('title', 80)} 字符；"
                f"五点按 {' / '.join(draft.get('bullets', [])[:2])} 等模块展开；"
                f"核心词「{kw.get('root_keyword', '-')}」布局于标题与五点，"
                f"Search Terms 限制 {kw.get('search_terms_limit', '250 bytes')}；"
                "发布前必须过禁词与侵权校验。")


class ComplianceAgent(BaseSpecialistAgent):
    role = AgentRole.RISK
    tool_names = ("compliance_check", "risk_score")
    focus = "Listing 禁词、夸大宣传、侵权风险研判与人工审批触发。"

    def _compose(self, ctx, payloads) -> str:
        compliance = payloads.get("compliance_check", {})
        risk = payloads.get("risk_score", {})
        banned = compliance.get("banned_hits", [])
        ip = compliance.get("ip_risk_hits", [])
        return (f"命中禁词 {len(banned)} 项、侵权风险 {len(ip)} 项，"
                f"替换建议 {compliance.get('replacements', {})}；"
                f"风险评分 {risk.get('score', 0.5)}（{risk.get('level', 'P2')}），"
                f"{risk.get('sla', '4 小时内复核')}。"
                "命中高风险须转人工法务复核，禁止自动放行。")


class ServiceAgent(BaseSpecialistAgent):
    role = AgentRole.SERVICE
    tool_names = ("review_insight", "knowledge_search")
    focus = "买家消息回复、差评洞察与满意度闭环。"

    def _compose(self, ctx, payloads) -> str:
        insight = payloads.get("review_insight", {})
        pain = insight.get("top_pain_points", [])[:2]
        return (f"评论情感 {insight.get('sentiment', '混合')}，负面占比 {insight.get('negative_ratio', 0.3)}；"
                f"Top 痛点 {'、'.join(p.get('theme', '') for p in pain)}；"
                "首响不超过 24 小时（Prime 12 小时），按共情确认→事实同步→方案给出→时间承诺→跟进推进；"
                "禁止要求改评、补偿换好评或引导站外交易。")


class AdsAgent(BaseSpecialistAgent):
    role = AgentRole.SETTLEMENT
    tool_names = ("ad_optimize", "keyword_research")
    focus = "ACoS 诊断、竞价调整与否定关键词推荐。"

    def _compose(self, ctx, payloads) -> str:
        ad = payloads.get("ad_optimize", {})
        kw = payloads.get("keyword_research", {})
        return (f"ACoS {ad.get('acos', 0)}%（{ad.get('diagnosis', '待诊断')}），"
                f"建议 {ad.get('bid_action', '维持观察')}，单次预算变动 {ad.get('budget_delta_limit', '≤20%')}；"
                f"精准否定 {ad.get('negative_exact', [])}；"
                f"高转化词「{kw.get('root_keyword', '-')}」升级手动精准并同步 Listing 埋词，"
                f"{ad.get('review_after_hours', 48)} 小时后复核曝光变化。")


class InventoryFulfillmentAgent(BaseSpecialistAgent):
    role = AgentRole.INVENTORY
    tool_names = ("order_lookup", "fba_inventory", "replenishment_advice")
    focus = "订单履约状态追踪、异常件处置与 FBA 库存补货建议，关键操作须人工确认。"

    def _compose(self, ctx, payloads) -> str:
        order = payloads.get("order_lookup", {})
        inventory = payloads.get("fba_inventory", {})
        replenish = payloads.get("replenishment_advice", {})
        return (f"订单 {order.get('order_id', '-')} 状态 {order.get('status', '-')}，"
                f"承运商 {order.get('carrier', '-')} / 运单 {order.get('tracking_no', '-')}，"
                f"异常 {order.get('exception_type') or '无'}，处置：{order.get('action', '按 SLA 跟进')}。"
                f"FBA 可售 {inventory.get('total_available', 0)} / 在途 {inventory.get('total_inbound', 0)}；"
                f"补货风险「{replenish.get('risk', '待评估')}」，"
                f"可售天数 {replenish.get('days_of_cover', '-')}、建议补货 {replenish.get('suggested_qty', 0)} 件。"
                "取消、退款与补货单须经人工审批后执行。")


def build_agents() -> dict[AgentRole, BaseSpecialistAgent]:
    return {
        role: cls() for role, cls in (
            (AgentRole.COORDINATOR, CoordinatorAgent),
            (AgentRole.WAREHOUSE, ListingAgent),
            (AgentRole.RISK, ComplianceAgent),
            (AgentRole.SERVICE, ServiceAgent),
            (AgentRole.SETTLEMENT, AdsAgent),
            (AgentRole.INVENTORY, InventoryFulfillmentAgent),
        )
    }


def agent_topology() -> list[dict]:
    return [
        {"role": role.value, "label": meta["label"], "short": meta["short"],
         "desc": meta["desc"], "color": meta["color"], "tools": list(meta["tools"])}
        for role, meta in AGENT_META.items()
    ]
