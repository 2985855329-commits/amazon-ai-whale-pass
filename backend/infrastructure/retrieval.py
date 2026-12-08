"""检索基础设施适配器：BGE-M3 向量 / Milvus 混合检索 / BM25 / Neo4j 图谱 /
BGE-Reranker 精排 / HyDE 与子查询改写。均为进程内实现，接口与真实中间件一致。
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter, defaultdict, deque

from ..domain.intent import INTENT_META, IntentType
from ..domain.knowledge import (
    IEmbedder, IGraphStore, ILexicalIndex, IQueryRewriter, IReranker, IVectorStore,
    KnowledgeDocument, QueryVariant, RetrievalCandidate, RetrievedDocument,
)
from ..domain.shared import clamp

INTENT_ENTITY_SEEDS: dict[IntentType, tuple[str, ...]] = {
    IntentType.LISTING_OPTIMIZATION: ("Listing", "商品合规"),
    IntentType.KEYWORD_MINING: ("关键词挖掘", "广告分析"),
    IntentType.COMPLIANCE_CHECK: ("商品合规", "夸大宣传"),
    IntentType.ORDER_FULFILLMENT: ("订单履约", "物流追踪"),
    IntentType.INVENTORY_REPLENISHMENT: ("库存补货", "可售天数"),
    IntentType.AD_OPTIMIZATION: ("广告分析", "ACoS"),
    IntentType.REVIEW_INSIGHT: ("评论分析", "差评痛点"),
    IntentType.BUYER_AFTER_SALES: ("买家售后", "订单履约"),
}

_STOPWORDS = {"的", "了", "吗", "呢", "请", "帮", "我", "怎么", "如何", "一下", "以及",
              "顺便", "还有", "同时", "需要", "想问", "请问", "是否", "可以", "这个", "一个"}


def lex_tokens(text: str) -> list[str]:
    """中文二元组 + 英文/数字词，作为 sparse / BM25 的统一词项。"""
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9]+", lowered)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def _stable_hash(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


class HashingEmbedder(IEmbedder):
    """BGE-M3 的本地代理：字符 n-gram hashing → L2 归一化稠密向量。"""

    def __init__(self, dim: int = 96) -> None:
        self.dim = dim

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        grams = list(lex_tokens(text))
        grams += [ch for ch in text.lower() if "\u4e00" <= ch <= "\u9fff"]
        for gram in grams:
            vector[_stable_hash(gram) % self.dim] += 1.0
        if any(vector):
            vector = [1.0 + math.log(v) if v > 0 else 0.0 for v in vector]
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class InMemoryMilvusStore(IVectorStore):
    """Milvus 混合检索代理：dense 向量 + sparse 词项，支持向量热更新版本号。"""

    def __init__(self, embedder: IEmbedder) -> None:
        self.embedder = embedder
        self._docs: dict[str, KnowledgeDocument] = {}
        self._dense: dict[str, list[float]] = {}
        self._sparse: dict[str, Counter] = {}
        self.version = 0
        self.df: Counter = Counter()

    def upsert(self, docs: list[KnowledgeDocument], embedder: IEmbedder | None = None) -> int:
        emb = embedder or self.embedder
        self._docs.clear()
        self._dense.clear()
        self._sparse.clear()
        self.df.clear()
        for doc in docs:
            self._docs[doc.doc_id] = doc
            self._dense[doc.doc_id] = emb.encode(doc.text)
            counter = Counter(lex_tokens(doc.text))
            self._sparse[doc.doc_id] = counter
            self.df.update(counter.keys())
        self.version += 1
        return len(docs)

    def hot_update(self, doc: KnowledgeDocument) -> int:
        """向量热更新：单文档写入，version 递增，供 Badcase 正负例回流使用。"""
        self._docs[doc.doc_id] = doc
        self._dense[doc.doc_id] = self.embedder.encode(doc.text)
        counter = Counter(lex_tokens(doc.text))
        self._sparse[doc.doc_id] = counter
        self.df.update(counter.keys())
        self.version += 1
        return self.version

    def _allowed(self, doc_id: str, collections: tuple[str, ...]) -> bool:
        return not collections or self._docs[doc_id].collection in collections

    def dense_search(self, vector: list[float], top_k: int,
                     collections: tuple[str, ...]) -> list[RetrievalCandidate]:
        scored = []
        for doc_id, vec in self._dense.items():
            if not self._allowed(doc_id, collections):
                continue
            score = sum(a * b for a, b in zip(vector, vec))
            scored.append((doc_id, score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [RetrievalCandidate(doc_id, "dense", i + 1, round(score, 5))
                for i, (doc_id, score) in enumerate(scored[:top_k]) if score > 0]

    def sparse_search(self, tokens: list[str], top_k: int,
                      collections: tuple[str, ...]) -> list[RetrievalCandidate]:
        n = max(1, len(self._docs))
        scored = []
        for doc_id, counter in self._sparse.items():
            if not self._allowed(doc_id, collections):
                continue
            score = 0.0
            for token in set(tokens):
                tf = counter.get(token, 0)
                if tf:
                    idf = math.log(1 + n / (1 + self.df.get(token, 0)))
                    score += (1 + math.log(tf)) * idf
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [RetrievalCandidate(doc_id, "sparse", i + 1, round(score, 5))
                for i, (doc_id, score) in enumerate(scored[:top_k])]

    def get(self, doc_id: str) -> KnowledgeDocument | None:
        return self._docs.get(doc_id)

    def all(self) -> list[KnowledgeDocument]:
        return list(self._docs.values())


class InMemoryBM25Index(ILexicalIndex):
    def __init__(self, docs: list[KnowledgeDocument]) -> None:
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
        for doc in docs:
            tokens = lex_tokens(doc.text)
            self._tf[doc.doc_id] = Counter(tokens)
            self._df.update(set(tokens))
        self._lengths = {d.doc_id: sum(self._tf[d.doc_id].values()) for d in docs}
        self._avg = sum(self._lengths.values()) / max(1, len(docs))
        self._collections = {d.doc_id: d.collection for d in docs}

    def search(self, tokens: list[str], top_k: int,
               collections: tuple[str, ...]) -> list[RetrievalCandidate]:
        n = len(self._tf)
        scored = []
        for doc_id, tf in self._tf.items():
            if collections and self._collections[doc_id] not in collections:
                continue
            length = self._lengths[doc_id]
            score = 0.0
            for token in set(tokens):
                freq = tf.get(token, 0)
                if not freq:
                    continue
                idf = math.log(1 + (n - self._df.get(token, 0) + 0.5)
                               / (self._df.get(token, 0) + 0.5))
                score += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * length / self._avg))
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [RetrievalCandidate(doc_id, "bm25", i + 1, round(score, 5))
                for i, (doc_id, score) in enumerate(scored[:top_k])]


class InMemoryGraphStore(IGraphStore):
    """Neo4j 代理：无向邻接表 BFS 展开，实体回连知识文档。"""

    def __init__(self, edges: list[dict], docs: list[KnowledgeDocument]) -> None:
        self._edges = edges
        self._adj: dict[str, set[str]] = defaultdict(set)
        for e in edges:
            self._adj[e["source"]].add(e["target"])
            self._adj[e["target"]].add(e["source"])
        self._entity_docs: dict[str, list[str]] = defaultdict(list)
        for doc in docs:
            for entity in doc.entities:
                self._entity_docs[entity].append(doc.doc_id)

    def seed_entities(self, query: str) -> list[str]:
        return [e for e in self._entity_docs if e in query]

    def neighbors(self, entity: str) -> list[str]:
        return sorted(self._adj.get(entity, set()))

    def expand(self, seeds: list[str], depth: int = 1) -> list[str]:
        seen = set(seeds)
        queue = deque((s, 0) for s in seeds)
        expanded: list[str] = []
        while queue:
            node, d = queue.popleft()
            if d >= depth:
                continue
            for nxt in sorted(self._adj.get(node, set())):
                if nxt in seen:
                    continue
                seen.add(nxt)
                expanded.append(nxt)
                queue.append((nxt, d + 1))
        return expanded

    def edges(self) -> list[dict]:
        return list(self._edges)

    def related_docs(self, entities: list[str]) -> list[str]:
        found: list[str] = []
        for entity in entities:
            found.extend(self._entity_docs.get(entity, []))
        return list(dict.fromkeys(found))


class HybridQueryRewriter(IQueryRewriter):
    """问题简化 + 子查询分解 + HyDE 假设文档 + GraphRAG 实体扩展。"""

    def __init__(self, graph: InMemoryGraphStore) -> None:
        self.graph = graph

    def rewrite(self, query: str, intents: tuple[IntentType, ...]) -> list[QueryVariant]:
        variants: list[QueryVariant] = []
        simplified = query
        for word in _STOPWORDS:
            simplified = simplified.replace(word, "")
        simplified = re.sub(r"[，,。？?！!；;\s]+", " ", simplified).strip()
        variants.append(QueryVariant("simplified", simplified or query))

        parts = [p.strip() for p in re.split(r"[，,；;。]|以及|同时|顺便|另外|还有|并且", query)
                 if len(p.strip()) >= 4]
        if len(parts) <= 1 and len(intents) > 1:
            parts = [f"{query} {INTENT_META[IntentType(i)].label}" for i in intents[:2]]
        for part in parts[:3]:
            variants.append(QueryVariant("sub_query", part))

        variants.append(QueryVariant(
            "hyde",
            f"针对「{simplified}」的标准运营答复应包含：适用业务范围与口径、时效或费率数值、"
            "责任方与系统动作、异常分级与升级路径、客户沟通话术、人工审批触发条件，"
            "并引用平台规则、物流政策、清关合规或海外仓 SOP 的具体条款。",
        ))

        seeds = self.graph.seed_entities(query)
        if seeds:
            expanded = self.graph.expand(seeds, depth=2)
            variants.append(QueryVariant("graph", " ".join(seeds + expanded)))
        return variants


class BGERerankerAdapter(IReranker):
    """BGE-Reranker 代理：query-doc 交叉特征精排（覆盖度 / 意图 / 权威 / 新鲜度 / 反馈）。"""

    def _snippet(self, doc: KnowledgeDocument, query: str) -> str:
        q_tokens = set(lex_tokens(query))
        best, best_hit = doc.content[:96], -1
        for sentence in re.split(r"[。；]", doc.content):
            if len(sentence) < 12:
                continue
            hit = len(q_tokens & set(lex_tokens(sentence)))
            if hit > best_hit:
                best, best_hit = sentence.strip(), hit
        return best[:110] + ("…" if len(best) > 110 else "")

    def rerank(self, query: str, docs: list[RetrievedDocument],
               intents: tuple[IntentType, ...]) -> list[RetrievedDocument]:
        q_tokens = set(lex_tokens(query))
        out: list[RetrievedDocument] = []
        for d in docs:
            d_tokens = set(lex_tokens(d.doc.text))
            coverage = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            intent_bonus = 0.14 if d.doc.intent in intents else 0.0
            authority = 0.10 * d.doc.authority
            freshness = 0.05 if d.doc.updated_at >= "2026-01-15" else 0.0
            multi_channel = 0.025 * len(d.channels)
            feedback = 0.01 * math.log1p(d.doc.positive_feedback) - 0.012 * d.doc.negative_feedback
            rrf = min(0.20, d.rrf_score * 9)
            score = clamp(0.50 * coverage + intent_bonus + authority + freshness
                          + multi_channel + feedback + rrf)
            out.append(RetrievedDocument(
                doc=d.doc, rrf_score=d.rrf_score, rerank_score=score,
                channels=d.channels, snippet=self._snippet(d.doc, query),
            ))
        out.sort(key=lambda x: -x.rerank_score)
        return [
            RetrievedDocument(d.doc, d.rrf_score, d.rerank_score, d.channels,
                              i + 1, d.snippet)
            for i, d in enumerate(out)
        ]
