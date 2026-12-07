"""可观测基础设施：Prometheus / LangSmith / Langfuse 导出适配器。"""
from __future__ import annotations

from ..domain.observability import IMetricsSink, ITraceExporter, MetricPoint, TraceSpan


class PrometheusMetricsSink(IMetricsSink):
    """Prometheus 抓取端适配器（进程内 registry）。"""

    name = "Prometheus"

    def __init__(self) -> None:
        self.registry: list[MetricPoint] = []

    def emit(self, point: MetricPoint) -> None:
        self.registry.append(point)

    def points(self) -> list[MetricPoint]:
        return list(self.registry)


class LangfuseTraceExporter(ITraceExporter):
    name = "Langfuse"

    def __init__(self) -> None:
        self.buffer: list[TraceSpan] = []

    def export(self, span: TraceSpan) -> None:
        self.buffer.append(span)


class LangSmithTraceExporter(ITraceExporter):
    name = "LangSmith"

    def __init__(self) -> None:
        self.buffer: list[TraceSpan] = []

    def export(self, span: TraceSpan) -> None:
        self.buffer.append(span)
