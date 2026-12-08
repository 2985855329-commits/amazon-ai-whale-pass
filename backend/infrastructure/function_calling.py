"""OpenAI 兼容 Function Calling 工具契约与响应解析。

真实 LLM 通过 ``tools`` 字段拿到 JSON Schema；本地代理用确定性规则模拟同样协议，
保证无 API Key 时也能演示完整的模型选工具 -> 工具回执 -> 模型汇总链路。
"""
from __future__ import annotations

import json
import re
from typing import Any

TOOL_PARAMETERS: dict[str, dict[str, Any]] = {
    "knowledge_search": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "检索关键词"}},
        "required": ["query"],
    },
    "asin_lookup": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "ASIN 或商品名"}},
        "required": ["query"],
    },
    "keyword_research": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "核心词或商品描述"}},
        "required": ["query"],
    },
    "listing_draft": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "商品信息与卖点"}},
        "required": ["query"],
    },
    "compliance_check": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "待扫描文案"}},
        "required": ["query"],
    },
    "review_insight": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "评论文本或差评描述"}},
        "required": ["query"],
    },
    "risk_score": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "风险描述"},
            "evidence_count": {"type": "integer", "description": "证据条数"},
        },
        "required": ["query"],
    },
    "ad_optimize": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "广告指标与优化目标"}},
        "required": ["query"],
    },
    "order_lookup": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "订单号或 ASIN，用于查询履约状态"}},
        "required": ["query"],
    },
    "fba_inventory": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "SKU 或 ASIN，用于查询 FBA 库存"}},
        "required": ["query"],
    },
    "replenishment_advice": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "SKU 或 ASIN，用于计算补货建议"}},
        "required": ["query"],
    },
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "knowledge_search": "检索亚马逊运营知识库，返回文档标题与 ID",
    "asin_lookup": "查询 ASIN 商品快照：标题、评分、Review 数、BSR、价格、FBA",
    "keyword_research": "扩展长尾词、场景词并给出埋词位置",
    "listing_draft": "生成标题、五点描述与 A+ 模块草稿",
    "compliance_check": "扫描禁词、夸大宣传、侵权风险并给出替换建议",
    "review_insight": "评论情感与痛点主题聚类",
    "risk_score": "按违规等级与证据充分度输出风险评分",
    "ad_optimize": "诊断 ACoS 并输出竞价与否定词建议",
    "order_lookup": "查询订单履约状态、承运商、运单号与异常件",
    "fba_inventory": "查询 FBA 可售、在途与预留库存",
    "replenishment_advice": "按销量、在途与提前期输出补货点和建议补货量",
}


def openai_tools(names: list[str] | None = None) -> list[dict[str, Any]]:
    """生成 OpenAI / DeepSeek / vLLM 兼容的 tools 数组。"""
    selected = names or list(TOOL_PARAMETERS)
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_DESCRIPTIONS.get(name, name),
                "parameters": TOOL_PARAMETERS[name],
            },
        }
        for name in selected
        if name in TOOL_PARAMETERS
    ]


def parse_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """解析模型返回的 tool_calls，参数非法时降级为空参数而非中断链路。"""
    calls: list[dict[str, Any]] = []
    for raw in message.get("tool_calls") or []:
        try:
            function = raw.get("function") or {}
            name = str(function.get("name") or "")
            arguments = function.get("arguments") or "{}"
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(args, dict):
                args = {}
            if name:
                calls.append({
                    "id": str(raw.get("id") or f"call_{len(calls) + 1}"),
                    "name": name,
                    "arguments": args,
                })
        except (TypeError, ValueError):
            continue
    return calls


def local_tool_plan(query: str, tools: list[dict[str, Any]],
                    tool_choice: str = "auto") -> list[dict[str, Any]]:
    """本地代理的确定性选工具逻辑，与实际 Function Calling 协议同构。"""
    if not tools:
        return []
    text = query.lower()
    available = {
        ((item.get("function") or {}).get("name") or item.get("name"))
        for item in tools
    }
    if tool_choice not in ("auto", "none", "required") and tool_choice in available:
        return [{"id": "call_local_1", "name": tool_choice, "arguments": {"query": query}}]
    if tool_choice == "none":
        return []

    rules: list[tuple[tuple[str, ...], str]] = [
        (("b0", "asin", "商品信息", "查一下"), "asin_lookup"),
        (("标题", "五点", "listing", "文案"), "listing_draft"),
        (("禁词", "合规", "风险", "fda"), "compliance_check"),
        (("acos", "广告", "竞价", "否定词"), "ad_optimize"),
        (("差评", "评论", "痛点"), "review_insight"),
        (("关键词", "埋词", "搜索词"), "keyword_research"),
        (("政策", "规则", "知识", "口径"), "knowledge_search"),
    ]
    picked: list[str] = []
    for keywords, name in rules:
        if name in available and any(k in text for k in keywords) and name not in picked:
            picked.append(name)
    if not picked and "asin_lookup" in available:
        picked.append("asin_lookup")
    return [
        {"id": f"call_local_{i + 1}", "name": name, "arguments": {"query": query}}
        for i, name in enumerate(picked[:3])
    ]


def tool_result_messages(results: list[dict[str, Any]]) -> list[dict[str, str]]:
    """把工具回执转成 OpenAI tool message。"""
    return [
        {
            "role": "tool",
            "tool_call_id": item.get("id", ""),
            "content": json.dumps(item.get("result", {}), ensure_ascii=False),
        }
        for item in results
    ]


def extract_json(text: str) -> dict[str, Any]:
    """从可能带 markdown 围栏或前后解释的文本中提取首个 JSON 对象。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(cleaned[start:end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def local_listing_draft(query: str, product: dict[str, Any],
                        keywords: dict[str, Any], evidence: list[str],
                        title_limit: int, bullet_limit: int) -> dict[str, Any]:
    """本地代理的 Listing 结构化草稿：用真实商品快照/关键词回填，保证零外部依赖也能演示。"""
    brand = str(product.get("brand") or "Generic").strip()
    source_title = str(product.get("title") or query).strip()
    core = re.sub(r"[^\w\u4e00-\u9fff]+", " ", source_title).strip()
    if brand:
        core = re.sub(r"^" + re.escape(brand) + r"\s+", "", core, flags=re.I).strip()
    root = str((keywords or {}).get("root_keyword") or core[:20]).strip()
    if re.fullmatch(r"[A-Z0-9]{10}", root, re.I):
        root = re.sub(r"^[A-Z0-9]{10}\s*", "", core, flags=re.I).strip()[:28] or core[:28]
    scene = "for Daily Use"
    title = f"{brand} {root or core[:28]} {scene}".strip()
    title = re.sub(r"\s+", " ", title)[:title_limit]

    seed_bullets = [str(b).strip() for b in (product.get("bullets") or []) if str(b).strip()]
    templates = [
        f"Core Advantage: {root or core[:24]} designed for everyday use.",
        "Material & Build: selected materials with durable construction.",
        "Use Scenario: suitable for home, office and travel scenarios.",
        "Specifications: check size, compatibility and package contents before ordering.",
        "Support: warranty and after-sales support per listing policy.",
    ]
    bullets: list[str] = []
    for i in range(5):
        text = seed_bullets[i] if i < len(seed_bullets) else templates[i]
        text = re.sub(r"\b(best|no\.?\s*1|perfect|guaranteed|fda approved|free shipping)\b",
                      "reliable", text, flags=re.I)
        bullets.append(text[:bullet_limit])

    long_tail = list((keywords or {}).get("long_tail") or [])[:4]
    search_terms = " ".join([root, *long_tail]).replace(",", " ")[:250]
    return {
        "title": title,
        "bullets": bullets,
        "search_terms": search_terms,
        "citations": [f"[{i + 1}]" for i in range(min(3, len(evidence)))],
        "compliance_notes": "本地证据约束草稿：发布前须执行禁词、侵权与认证凭证校验。",
        "draft_source": "local-evidence-template",
    }


LISTING_SYSTEM_PROMPT = (
    "你是亚马逊资深 Listing 文案与合规审核专家。只依据提供的商品快照、关键词和检索证据创作，"
    "禁止臆造认证、功效、销量、排名与平台背书。必须输出严格 JSON，不要 markdown 围栏，字段为："
    "title（字符串）、bullets（恰好 5 个字符串数组）、search_terms（字符串）、"
    "citations（证据编号数组）、compliance_notes（字符串）。"
    "标题采用 品牌 + 核心词 + 关键属性 + 适用场景 结构，禁止 best / No.1 / FDA approved / "
    "free shipping / Amazon's choice 等违规词。每条五点以大写卖点短语开头，"
    "覆盖核心差异、材质工艺、使用场景、规格参数、售后保障，不写价格与促销。"
    "search_terms 不超过 250 bytes，空格分隔，不与标题重复。"
)


def build_listing_messages(query: str, evidence: list[str], product: dict[str, Any],
                           keywords: dict[str, Any], title_limit: int,
                           bullet_limit: int, tone: str = "professional",
                           target_audience: str = "", compliance_notes: str = "") -> tuple[str, str]:
    evidence_block = "\n".join(f"[{i + 1}] {item}" for i, item in enumerate(evidence[:6])) or "（无证据）"
    product_block = json.dumps(product, ensure_ascii=False) if product else "（未命中商品目录）"
    keyword_block = json.dumps(keywords, ensure_ascii=False) if keywords else "（无关键词回执）"
    user = (
        f"创作需求：{query}\n"
        f"语气风格：{tone}；目标人群：{target_audience or '通用消费者'}。\n"
        f"标题上限 {title_limit} 字符，每条五点上限 {bullet_limit} 字符。\n"
        f"商品快照：{product_block}\n"
        f"关键词研究：{keyword_block}\n"
        f"检索证据：\n{evidence_block}\n"
        f"合规提示：{compliance_notes or '发布前须经禁词与侵权校验'}"
    )
    return LISTING_SYSTEM_PROMPT, user
