"""基础设施层：领域端口的可运行适配器。

所有适配器均为进程内实现，接口与真实中间件对齐：
  Qwen3 / vLLM   ← LocalQwenAdapter
  Milvus         ← InMemoryMilvusStore
  Neo4j          ← InMemoryGraphStore
  PostgreSQL     ← InMemoryStateRepository / SessionRepository
  Redis          ← InMemoryAICache
  Prometheus     ← PrometheusMetricsSink
  Langfuse       ← InMemoryTraceExporter
替换时只需在 bootstrap.py 组合根切换实现，领域层与应用层零改动。
"""
