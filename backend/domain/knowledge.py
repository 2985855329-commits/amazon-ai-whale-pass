"""限界上下文：混合检索知识增强。

实体：KnowledgeDocument、RetrievedDocument、RetrievalResult
领域服务：RRFusionService（RRF 融合）、ContextBudgetService（上下文裁剪）
端口：IEmbedder / IVectorStore / ILexicalIndex / IGraphStore / IQueryRewriter / IReranker
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .intent import IntentType
from .shared import token_estimate


@dataclass(frozen=True)
class KnowledgeDocument:
    doc_id: str
    title: str
    intent: IntentType
    collection: str
    source: str
    content: str
    tags: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    authority: float = 0.8
    updated_at: str = "2026-01-15"
    positive_feedback: int = 0
    negative_feedback: int = 0

    def as_dict(self) -> dict:
        return {
            "doc_id": self.doc_id, "title": self.title,
            "intent": self.intent.value, "collection": self.collection,
            "source": self.source, "content": self.content,
            "tags": list(self.tags), "entities": list(self.entities),
            "authority": self.authority, "updated_at": self.updated_at,
            "positive_feedback": self.positive_feedback,
            "negative_feedback": self.negative_feedback,
        }

    @property
    def text(self) -> str:
        return f"{self.title}。{'、'.join(self.tags)}。{self.content}"


@dataclass(frozen=True)
class QueryVariant:
    kind: str  # simplified | sub_query | hyde | graph
    text: str


@dataclass(frozen=True)
class RetrievalCandidate:
    doc_id: str
    channel: str
    rank: int
    score: float


@dataclass(frozen=True)
class RetrievedDocument:
    doc: KnowledgeDocument
    rrf_score: float
    rerank_score: float
    channels: tuple[str, ...]
    rank: int = 0
    snippet: str = ""

    def as_dict(self) -> dict:
        return {
            "doc_id": self.doc.doc_id, "title": self.doc.title,
            "source": self.doc.source, "collection": self.doc.collection,
            "intent": self.doc.intent.value, "snippet": self.snippet,
            "content": self.doc.content, "tags": list(self.doc.tags),
            "rrf_score": round(self.rrf_score, 5),
            "rerank_score": round(self.rerank_score, 4),
            "channels": list(self.channels), "rank": self.rank,
        }


@dataclass
class RetrievalResult:
    variants: list[QueryVariant] = field(default_factory=list)
    candidates: list[RetrievalCandidate] = field(default_factory=list)
    fused: list[RetrievedDocument] = field(default_factory=list)
    reranked: list[RetrievedDocument] = field(default_factory=list)
    context: list[RetrievedDocument] = field(default_factory=list)
    graph_entities: list[str] = field(default_factory=list)
    trimmed: int = 0
    context_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def context_text(self) -> str:
        return "\n\n".join(
            f"[{i + 1}] {d.doc.title}（{d.doc.source}）\n{d.doc.content}"
            for i, d in enumerate(self.context)
        )

    def as_dict(self) -> dict:
        return {
            "variants": [{"kind": v.kind, "text": v.text} for v in self.variants],
            "candidate_count": len(self.candidates),
            "channel_stats": {
                ch: sum(1 for c in self.candidates if c.channel == ch)
                for ch in sorted({c.channel for c in self.candidates})
            },
            "fused": [d.as_dict() for d in self.fused],
            "reranked": [d.as_dict() for d in self.reranked],
            "context": [d.as_dict() for d in self.context],
            "graph_entities": self.graph_entities,
            "trimmed": self.trimmed,
            "context_tokens": self.context_tokens,
            "latency_ms": round(self.latency_ms, 2),
        }


@runtime_checkable
class IEmbedder(Protocol):
    dim: int

    def encode(self, text: str) -> list[float]: ...


@runtime_checkable
class IVectorStore(Protocol):
    """端口：Milvus 混合检索（dense + sparse），支持向量热更新。"""
    version: int

    def upsert(self, docs: list[KnowledgeDocument], embedder: IEmbedder) -> int: ...
    def dense_search(self, vector: list[float], top_k: int,
                     collections: tuple[str, ...]) -> list[RetrievalCandidate]: ...
    def sparse_search(self, tokens: list[str], top_k: int,
                      collections: tuple[str, ...]) -> list[RetrievalCandidate]: ...
    def get(self, doc_id: str) -> KnowledgeDocument | None: ...
    def all(self) -> list[KnowledgeDocument]: ...


@runtime_checkable
class ILexicalIndex(Protocol):
    def search(self, tokens: list[str], top_k: int,
               collections: tuple[str, ...]) -> list[RetrievalCandidate]: ...


@runtime_checkable
class IGraphStore(Protocol):
    """端口：Neo4j 业务知识图谱（GraphRAG 实体扩展）。"""
    def expand(self, seeds: list[str], depth: int = 1) -> list[str]: ...
    def neighbors(self, entity: str) -> list[str]: ...
    def edges(self) -> list[dict]: ...
    def related_docs(self, entities: list[str]) -> list[str]: ...


@runtime_checkable
class IQueryRewriter(Protocol):
    """端口：HyDE / 子查询分解 / 问题简化 / GraphRAG 查询改写。"""
    def rewrite(self, query: str, intents: tuple[IntentType, ...]) -> list[QueryVariant]: ...


@runtime_checkable
class IReranker(Protocol):
    """端口：BGE-Reranker 精排。"""
    def rerank(self, query: str, docs: list[RetrievedDocument],
               intents: tuple[IntentType, ...]) -> list[RetrievedDocument]: ...


class RRFusionService:
    """Reciprocal Rank Fusion：Σ 1 / (k + rank)，消除多路召回量纲差异。"""

    def __init__(self, k: int = 60, weights: dict[str, float] | None = None) -> None:
        self.k = k
        self.weights = weights or {}

    def fuse(self, candidates: list[RetrievalCandidate],
             docs: dict[str, KnowledgeDocument]) -> list[RetrievedDocument]:
        acc: dict[str, float] = {}
        channels: dict[str, set[str]] = {}
        for c in candidates:
            w = self.weights.get(c.channel, 1.0)
            acc[c.doc_id] = acc.get(c.doc_id, 0.0) + w / (self.k + c.rank)
            channels.setdefault(c.doc_id, set()).add(c.channel)
        fused = [
            RetrievedDocument(
                doc=docs[doc_id], rrf_score=score, rerank_score=0.0,
                channels=tuple(sorted(channels[doc_id])),
            )
            for doc_id, score in acc.items() if doc_id in docs
        ]
        fused.sort(key=lambda d: (-d.rrf_score, -len(d.channels), d.doc.doc_id))
        return fused


class ContextBudgetService:
    """上下文裁剪：按 token 预算截断，控制噪声与推理时延。"""

    def __init__(self, budget_tokens: int, top_k: int) -> None:
        self.budget_tokens = budget_tokens
        self.top_k = top_k

    def trim(self, docs: list[RetrievedDocument]) -> tuple[list[RetrievedDocument], int, int]:
        kept: list[RetrievedDocument] = []
        used = 0
        for d in docs[: self.top_k + 3]:
            cost = token_estimate(d.doc.content) + 12
            if used + cost > self.budget_tokens and kept:
                continue
            used += cost
            kept.append(d)
            if len(kept) >= self.top_k:
                break
        return kept, max(0, len(docs) - len(kept)), used
