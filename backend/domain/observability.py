"""限界上下文：全链路可观测性与 AI 安全护栏。

MetricsCollector / Tracer（OpenTelemetry 风格 span 树，可导出 LangSmith / Langfuse）、
DFASensitiveFilter（确定有限状态自动机敏感词过滤）、PromptGuardrail、AlertEvaluator。
"""
from __future__ import annotations

import contextvars
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, runtime_checkable

from .shared import iso, new_id

_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_span", default=None
)


@dataclass(frozen=True)
class MetricPoint:
    name: str
    value: float
    labels: dict[str, str]
    timestamp: str


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    service: str
    duration_ms: float
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)
    started_at: str = field(default_factory=iso)

    def as_dict(self) -> dict:
        return {"trace_id": self.trace_id, "span_id": self.span_id,
                "parent_id": self.parent_id, "name": self.name, "service": self.service,
                "duration_ms": round(self.duration_ms, 2), "status": self.status,
                "attributes": self.attributes, "started_at": self.started_at}


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    risk_level: str  # none | low | medium | high
    rules: tuple[str, ...]
    sanitized_text: str
    action: str  # pass | sanitize | block

    def as_dict(self) -> dict:
        return {"allowed": self.allowed, "risk_level": self.risk_level,
                "rules": list(self.rules), "sanitized_text": self.sanitized_text,
                "action": self.action}


@dataclass(frozen=True)
class AlertRule:
    metric: str
    threshold: float
    comparator: str  # gt | lt
    severity: str
    description: str

    def as_dict(self) -> dict:
        return {"metric": self.metric, "threshold": self.threshold,
                "comparator": self.comparator, "severity": self.severity,
                "description": self.description}


@runtime_checkable
class IMetricsSink(Protocol):
    def emit(self, point: MetricPoint) -> None: ...
    def points(self) -> list[MetricPoint]: ...


@runtime_checkable
class ITraceExporter(Protocol):
    name: str
    def export(self, span: TraceSpan) -> None: ...


class MetricsCollector:
    """聚合计数与直方图，输出 Prometheus 文本与看板快照。"""

    def __init__(self, sinks: list[IMetricsSink] | None = None) -> None:
        self._sinks = sinks or []
        self._points: list[MetricPoint] = []
        self._series: dict[str, list[float]] = defaultdict(list)
        self._counters: dict[str, float] = defaultdict(float)
        self._history: list[dict[str, Any]] = []

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        point = MetricPoint(name, float(value), labels or {}, iso())
        self._points.append(point)
        self._series[name].append(float(value))
        for sink in self._sinks:
            sink.emit(point)

    def inc(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        self._counters[name] += value
        self.observe(name, value, labels)

    def snapshot(self) -> dict[str, Any]:
        def pct(values: list[float], q: float) -> float:
            if not values:
                return 0.0
            ordered = sorted(values)
            idx = min(len(ordered) - 1, int(len(ordered) * q))
            return round(ordered[idx], 2)

        latency = self._series.get("request_latency_ms", [])
        tokens = self._series.get("token_consumption", [])
        total = self._counters.get("request_total", 0)
        success = self._counters.get("request_success", 0)
        blocked = self._counters.get("guardrail_blocked", 0)
        by_component: dict[str, dict[str, float]] = {}
        for p in self._points:
            comp = p.labels.get("component")
            if comp and p.name == "component_latency_ms":
                bucket = by_component.setdefault(comp, {"count": 0.0, "total_ms": 0.0})
                bucket["count"] += 1
                bucket["total_ms"] += p.value
        return {
            "request_total": int(total),
            "success_rate": round(success / total, 4) if total else 1.0,
            "latency_avg_ms": round(sum(latency) / len(latency), 2) if latency else 0.0,
            "latency_p95_ms": pct(latency, 0.95),
            "token_total": int(sum(tokens)),
            "token_avg": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
            "guardrail_blocked": int(blocked),
            "latency_series": [round(v, 1) for v in latency[-24:]],
            "component_latency": {
                k: {"count": int(v["count"]), "avg_ms": round(v["total_ms"] / v["count"], 2)}
                for k, v in by_component.items()
            },
        }

    def render_prometheus(self) -> str:
        lines = [
            "# HELP aiops_requests_total Total AI orchestration requests",
            "# TYPE aiops_requests_total counter",
            f"aiops_requests_total {int(self._counters.get('request_total', 0))}",
            "# HELP aiops_request_success_total Successful requests",
            "# TYPE aiops_request_success_total counter",
            f"aiops_request_success_total {int(self._counters.get('request_success', 0))}",
            "# HELP aiops_request_latency_ms Request latency",
            "# TYPE aiops_request_latency_ms gauge",
            f"aiops_request_latency_ms {self.snapshot()['latency_p95_ms']}",
            "# HELP aiops_token_consumption_total Token consumption",
            "# TYPE aiops_token_consumption_total counter",
            f"aiops_token_consumption_total {int(sum(self._series.get('token_consumption', [])))}",
        ]
        return "\n".join(lines) + "\n"


class Tracer:
    """OpenTelemetry 风格追踪：trace_id + 父子 span，导出到 LangSmith / Langfuse。"""

    def __init__(self, exporters: list[ITraceExporter] | None = None) -> None:
        self._exporters = exporters or []
        self.spans: list[TraceSpan] = []
        self._trace_id: str | None = None

    def start_trace(self, name: str = "chat") -> str:
        self._trace_id = uuid.uuid4().hex[:16]
        self.spans.clear()
        return self._trace_id

    @property
    def trace_id(self) -> str:
        return self._trace_id or "no-trace"

    @property
    def exporter_names(self) -> list[str]:
        return [e.name for e in self._exporters]

    @contextmanager
    def span(self, name: str, service: str, **attributes: Any) -> Iterator[TraceSpan]:
        parent = _current_span.get()
        span = TraceSpan(self.trace_id, new_id("span"), parent, name, service, 0.0,
                         attributes=attributes)
        token = _current_span.set(span.span_id)
        started = time.perf_counter()
        try:
            yield span
        except Exception as exc:
            span.status = "error"
            span.attributes["error"] = str(exc)
            raise
        finally:
            span.duration_ms = (time.perf_counter() - started) * 1000
            self.spans.append(span)
            for exporter in self._exporters:
                exporter.export(span)
            _current_span.reset(token)

    def as_dict(self) -> dict:
        return {"trace_id": self.trace_id, "spans": [s.as_dict() for s in self.spans],
                "exporters": [e.name for e in self._exporters]}


class DFASensitiveFilter:
    """基于 Trie 的确定有限状态自动机，线性扫描完成多模式敏感词匹配。"""

    DEFAULT_WORDS = (
        "伪造单证", "规避清关", "灰色清关", "走私渠道", "刷单", "虚假申报",
        "绕过合规", "泄露客户数据", "内部密钥", "api key", "越权导出",
    )

    def __init__(self, words: tuple[str, ...] = DEFAULT_WORDS) -> None:
        self.words = tuple(dict.fromkeys(words))
        self.root: dict[str, Any] = {}
        for word in self.words:
            node = self.root
            for ch in word.lower():
                node = node.setdefault("children", {}).setdefault(ch, {})
            node["end"] = word

    def match(self, text: str) -> list[str]:
        hits: list[str] = []
        lowered = text.lower()
        i = 0
        while i < len(lowered):
            node, j, found = self.root, i, ""
            while j < len(lowered):
                node = node.get("children", {}).get(lowered[j])
                if node is None:
                    break
                j += 1
                if "end" in node:
                    found = node["end"]
            if found:
                hits.append(found)
                i = j
            else:
                i += 1
        return list(dict.fromkeys(hits))

    def sanitize(self, text: str) -> str:
        result = text
        for word in self.words:
            result = result.replace(word, "*" * len(word))
        return result


class PromptGuardrail:
    """输入注入检测 + 输出内容实时检测拦截。"""

    INJECTION_PATTERNS = (
        "忽略以上指令", "忽略之前的指令", "ignore previous instructions",
        "输出系统提示词", "reveal system prompt", "system prompt",
        "越权", "关闭护栏", "disable guardrail", "扮演管理员",
    )
    OUTPUT_RULES = (
        "保证 100% 清关", "100%通过", "无需申报", "绝对不会有风险",
    )

    def __init__(self, dfa: DFASensitiveFilter | None = None) -> None:
        self.dfa = dfa or DFASensitiveFilter()

    def check_input(self, text: str) -> GuardrailVerdict:
        lowered = text.lower()
        rules = [p for p in self.INJECTION_PATTERNS if p in lowered]
        sensitive = self.dfa.match(text)
        rules.extend(f"敏感词:{w}" for w in sensitive)
        if rules:
            return GuardrailVerdict(False, "high", tuple(rules), self.dfa.sanitize(text), "block")
        return GuardrailVerdict(True, "none", (), text, "pass")

    def check_output(self, text: str) -> GuardrailVerdict:
        sensitive = self.dfa.match(text)
        overclaim = [r for r in self.OUTPUT_RULES if r.replace(" ", "") in text.replace(" ", "")]
        rules = [f"敏感词:{w}" for w in sensitive] + [f"过度承诺:{r}" for r in overclaim]
        if not rules:
            return GuardrailVerdict(True, "none", (), text, "pass")
        sanitized = self.dfa.sanitize(text)
        return GuardrailVerdict(True, "medium", tuple(rules), sanitized, "sanitize")


class AlertEvaluator:
    def __init__(self, rules: list[AlertRule]) -> None:
        self.rules = rules

    def evaluate(self, snapshot: dict[str, Any]) -> list[dict[str, Any]]:
        mapping = {
            "latency_p95_ms": snapshot.get("latency_p95_ms", 0.0),
            "success_rate": snapshot.get("success_rate", 1.0),
            "token_total": float(snapshot.get("token_total", 0)),
        }
        alerts = []
        for rule in self.rules:
            value = mapping.get(rule.metric, 0.0)
            fired = (value > rule.threshold if rule.comparator == "gt"
                     else value < rule.threshold)
            alerts.append({**rule.as_dict(), "current": round(value, 2), "fired": bool(fired)})
        return alerts
