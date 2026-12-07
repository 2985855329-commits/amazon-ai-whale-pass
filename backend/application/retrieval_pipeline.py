"""应用服务：AgenticRAG 混合检索链路编排。

HyDE / 子查询分解 / 问题简化 / GraphRAG → dense + sparse + BM25 + graph 多路召回
→ RRF 融合 → BGE-Reranker 精排 → 上下文裁剪。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ..config import Settings
from ..domain.intent import RouteDecision
from ..domain.knowledge import (
    IReranker, QueryVariant, RetrievalCandidate, RetrievalResult, RetrievedDocument,
    RRFusionService, ContextBudgetService,
)
from ..infrastructure.retrieval import (
    INTENT_ENTITY_SEEDS, HashingEmbedder, HybridQueryRewriter, InMemoryBM25Index,
    InMemoryGraphStore, InMemoryMilvusStore, lex_tokens,
)


@dataclass
class RetrievalPipeline:
    rewriter: HybridQueryRewriter
    embedder: HashingEmbedder
    vector_store: InMemoryMilvusStore
    bm25: InMemoryBM25Index
    graph: InMemoryGraphStore
    reranker: IReranker
    fusion: RRFusionService
    budget: ContextBudgetService
    settings: Settings
    tracer: object

    def retrieve(self, query: str, route: RouteDecision) -> RetrievalResult:
        started = time.perf_counter()
        result = RetrievalResult()
        broad = route.strategy in ("broad", "clarify")
        collections: tuple[str, ...] = () if broad else route.collections
        top_k = self.settings.recall_top_k

        with self.tracer.span("query_rewrite", "AgenticRAG", query=query) as span:
            variants = self.rewriter.rewrite(query, route.intents)
            result.variants = variants
            span.attributes["variant_count"] = len(variants)

        with self.tracer.span("multi_recall", "HybridRetrieval",
                              strategy=route.strategy) as span:
            for variant in variants:
                if variant.kind == "graph":
                    continue
                channel = {
                    "simplified": "dense", "sub_query": "sub_query", "hyde": "hyde",
                }.get(variant.kind, "dense")
                hits = self.vector_store.dense_search(
                    self.embedder.encode(variant.text), top_k, collections
                )
                result.candidates.extend(
                    RetrievalCandidate(h.doc_id, channel, h.rank, h.score) for h in hits
                )
            tokens = lex_tokens(query)
            result.candidates.extend(
                self.vector_store.sparse_search(tokens, top_k, collections)
            )
            result.candidates.extend(self.bm25.search(tokens, top_k, collections))

            seeds = list(dict.fromkeys(
                self.graph.seed_entities(query)
                + [e for i in route.intents
                   for e in INTENT_ENTITY_SEEDS.get(i, ())]
            ))
            expanded = self.graph.expand(seeds, depth=2)
            result.graph_entities = seeds + expanded
            for rank, doc_id in enumerate(self.graph.related_docs(result.graph_entities)[:top_k], 1):
                result.candidates.append(RetrievalCandidate(doc_id, "graph", rank, 0.5))
            span.attributes["candidate_count"] = len(result.candidates)

        doc_map = {d.doc_id: d for d in self.vector_store.all()}
        with self.tracer.span("rrf_fusion", "RRF", k=self.settings.rrf_k):
            result.fused = self.fusion.fuse(result.candidates, doc_map)[: top_k * 2]

        with self.tracer.span("bge_reranker", "BGE-Reranker", candidates=len(result.fused)):
            result.reranked = self.reranker.rerank(query, result.fused, route.intents)

        with self.tracer.span("context_trim", "ContextBudget",
                              budget=self.settings.context_budget_tokens):
            context, trimmed, used = self.budget.trim(result.reranked)
            result.context = [
                RetrievedDocument(d.doc, d.rrf_score, d.rerank_score, d.channels,
                                  d.rank, d.snippet)
                for d in context
            ]
            result.trimmed = trimmed
            result.context_tokens = used

        result.latency_ms = (time.perf_counter() - started) * 1000
        return result
