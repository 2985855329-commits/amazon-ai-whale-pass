"""限界上下文：Listing 合规扫描与自动改写。

真正执行：输入 Listing 文本 → DFA 禁词扫描 → 规则替换 → 输出改写后文本，
而不是只返回"建议人工复核"。命中侵权词时标记人工审批，不自动放行。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .shared import iso


@dataclass(frozen=True)
class ComplianceRule:
    word: str
    category: str
    replacement: str
    risk: str  # low | medium | high


# 规则库对齐 KB-005 / KB-006：绝对化、医疗功效、促销诱导、平台背书、侵权
RULES: tuple[ComplianceRule, ...] = (
    ComplianceRule("best", "绝对化用语", "highly rated", "medium"),
    ComplianceRule("no.1", "绝对化用语", "top-rated（需有依据）", "high"),
    ComplianceRule("number one", "绝对化用语", "leading", "medium"),
    ComplianceRule("perfect", "绝对化用语", "excellent", "medium"),
    ComplianceRule("100% safe", "绝对化用语", "reliable in daily use", "high"),
    ComplianceRule("guaranteed", "绝对化用语", "backed by warranty", "medium"),
    ComplianceRule("cure", "医疗功效", "supports daily wellness", "high"),
    ComplianceRule("treat", "医疗功效", "helps with", "high"),
    ComplianceRule("fda approved", "医疗功效", "meets applicable standards（需凭证）", "high"),
    ComplianceRule("free shipping", "促销诱导", "shipping per platform policy", "medium"),
    ComplianceRule("discount", "促销诱导", "competitive value", "low"),
    ComplianceRule("sale", "促销诱导", "available now", "low"),
    ComplianceRule("amazon's choice", "平台背书", "（删除，除非已获官方标识）", "high"),
    ComplianceRule("#1 best seller", "平台背书", "popular among customers（需依据）", "high"),
    ComplianceRule("apple", "商标侵权", "（替换为自有品牌或通用品类词）", "high"),
    ComplianceRule("nike", "商标侵权", "（替换为自有品牌或通用品类词）", "high"),
    ComplianceRule("disney", "商标侵权", "（替换为自有品牌或通用品类词）", "high"),
)


@dataclass(frozen=True)
class ComplianceHit:
    word: str
    category: str
    risk: str
    replacement: str
    start: int
    end: int

    def as_dict(self) -> dict:
        return {"word": self.word, "category": self.category, "risk": self.risk,
                "replacement": self.replacement, "position": [self.start, self.end]}


@dataclass
class ComplianceResult:
    scan_id: str
    original_text: str
    rewritten_text: str
    hits: list[ComplianceHit]
    pass_rate: float
    risk_level: str
    needs_manual_review: bool
    scanned_at: str

    def as_dict(self) -> dict:
        return {
            "scan_id": self.scan_id,
            "original_text": self.original_text,
            "rewritten_text": self.rewritten_text,
            "hit_count": len(self.hits),
            "hits": [h.as_dict() for h in self.hits],
            "pass_rate": round(self.pass_rate, 3),
            "risk_level": self.risk_level,
            "needs_manual_review": self.needs_manual_review,
            "scanned_at": self.scanned_at,
        }


class ComplianceScanner:
    """DFA 风格多模式扫描 + 规则替换（大小写不敏感，保留原文格式）。"""

    def scan(self, text: str, scan_id: str = "") -> ComplianceResult:
        source = text or ""
        lowered = source.lower()
        hits: list[ComplianceHit] = []
        occupied: list[tuple[int, int]] = []

        for rule in RULES:
            for match in re.finditer(re.escape(rule.word), lowered):
                start, end = match.start(), match.end()
                if any(start < oe and end > os for os, oe in occupied):
                    continue
                occupied.append((start, end))
                hits.append(ComplianceHit(
                    rule.word, rule.category, rule.risk, rule.replacement, start, end,
                ))

        hits.sort(key=lambda h: h.start)
        pieces: list[str] = []
        cursor = 0
        for hit in hits:
            pieces.append(source[cursor:hit.start])
            pieces.append(hit.replacement)
            cursor = hit.end
        pieces.append(source[cursor:])
        rewritten = "".join(pieces)

        high = any(h.risk == "high" for h in hits)
        medium = any(h.risk == "medium" for h in hits)
        risk_level = "high" if high else "medium" if medium else "low" if hits else "none"
        # 通过率 = 未命中词占比，长度按命中词数归一化
        word_count = max(1, len(re.findall(r"\b\w+\b|[\u4e00-\u9fff]", source)))
        pass_rate = max(0.0, 1.0 - len(hits) / word_count)

        return ComplianceResult(
            scan_id=scan_id or f"cmp-{abs(hash(source)) % 10**9}",
            original_text=source,
            rewritten_text=rewritten,
            hits=hits,
            pass_rate=pass_rate,
            risk_level=risk_level,
            needs_manual_review=high,
            scanned_at=iso(),
        )
