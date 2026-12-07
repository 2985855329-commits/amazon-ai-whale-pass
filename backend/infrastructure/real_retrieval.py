"""真实检索组件适配器：BGE-M3 / pgvector / BGE-Reranker。

默认不安装重型依赖也能运行：任一组件不可用时自动回退到现有进程内代理，
通过 /api/v1/health 与评测报告可确认当前实际 provider。
"""
from __future__ import annotations

from typing import Any

from ..config import Settings
from ..domain.knowledge import KnowledgeDocument, RetrievalCandidate, RetrievedDocument
from .retrieval import BGERerankerAdapter, HashingEmbedder, InMemoryMilvusStore


class BGEM3Embedder:
    """BGE-M3 稠密向量；未安装 sentence-transformers 时回退哈希向量。"""

    def __init__(self, model_name: str, device: str = "cpu", dim: int = 1024) -> None:
        self.model_name = model_name
        self.device = device
        self.dim = dim
        self.provider = "hash-fallback"
        self._model: Any = None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(model_name, device=device)
            self.dim = int(self._model.get_sentence_embedding_dimension() or dim)
            self.provider = "bge-m3"
        except Exception:
            self._fallback = HashingEmbedder(dim)

    def encode(self, text: str) -> list[float]:
        if self._model is None:
            return self._fallback.encode(text)
        vector = self._model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return [float(v) for v in vector.tolist()]


class PgVectorStore(InMemoryMilvusStore):
    """pgvector 向量库；未配置 DATABASE_URL 或缺少 psycopg 时回退内存向量库。"""

    def __init__(self, embedder: Any, database_url: str, table: str = "knowledge_embeddings") -> None:
        super().__init__(embedder)
        self.table = table
        self.provider = "memory-fallback"
        self._conn: Any = None
        if database_url:
            try:
                import psycopg  # type: ignore

                self._conn = psycopg.connect(database_url)
                with self._conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    cur.execute(
                        f"CREATE TABLE IF NOT EXISTS {table} ("
                        "doc_id TEXT PRIMARY KEY, collection TEXT, content TEXT, embedding vector)"
                    )
                self._conn.commit()
                self.provider = "pgvector"
            except Exception:
                self._conn = None

    @staticmethod
    def _vector_literal(vector: list[float]) -> str:
        return "[" + ",".join(f"{v:.6f}" for v in vector) + "]"

    def upsert(self, docs: list[KnowledgeDocument], embedder: Any | None = None) -> int:
        count = super().upsert(docs, embedder)
        if self._conn is None:
            return count
        emb = embedder or self.embedder
        with self._conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table}")
            for doc in docs:
                cur.execute(
                    f"INSERT INTO {self.table} (doc_id, collection, content, embedding) "
                    "VALUES (%s,%s,%s,%s::vector)",
                    (doc.doc_id, doc.collection, doc.text, self._vector_literal(emb.encode(doc.text))),
                )
        self._conn.commit()
        return count

    def hot_update(self, doc: KnowledgeDocument) -> int:
        version = super().hot_update(doc)
        if self._conn is not None:
            with self._conn.cursor() as cur:
                cur.execute(
                    f"INSERT INTO {self.table} (doc_id, collection, content, embedding) "
                    "VALUES (%s,%s,%s,%s::vector) ON CONFLICT (doc_id) DO UPDATE SET "
                    "collection=EXCLUDED.collection, content=EXCLUDED.content, embedding=EXCLUDED.embedding",
                    (doc.doc_id, doc.collection, doc.text,
                     self._vector_literal(self.embedder.encode(doc.text))),
                )
            self._conn.commit()
        return version

    def dense_search(self, vector: list[float], top_k: int,
                     collections: tuple[str, ...]) -> list[RetrievalCandidate]:
        if self._conn is None:
            return super().dense_search(vector, top_k, collections)
        literal = self._vector_literal(vector)
        where = "WHERE collection = ANY(%s)" if collections else ""
        params: tuple = (literal, literal, list(collections), top_k) if collections else (literal, literal, top_k)
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT doc_id, 1 - (embedding <=> %s::vector) AS score "
                f"FROM {self.table} {where} ORDER BY embedding <=> %s::vector LIMIT %s",
                params,
            )
            rows = cur.fetchall()
        return [
            RetrievalCandidate(doc_id, "dense", i + 1, round(float(score), 5))
            for i, (doc_id, score) in enumerate(rows)
        ]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()


class CrossEncoderReranker:
    """BGE-Reranker 精排；未安装模型时回退现有启发式精排。"""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.provider = "heuristic-fallback"
        self._model: Any = None
        self._fallback = BGERerankerAdapter()
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(model_name, device=device)
            self.provider = "bge-reranker"
        except Exception:
            self._model = None

    def rerank(self, query: str, docs: list[RetrievedDocument],
               intents: tuple[Any, ...]) -> list[RetrievedDocument]:
        if self._model is None or not docs:
            return self._fallback.rerank(query, docs, intents)
        pairs = [[query, d.doc.title + "\n" + d.doc.content[:400]] for d in docs]
        scores = self._model.predict(pairs, show_progress_bar=False)
        ranked = [
            RetrievedDocument(
                doc=d.doc, rrf_score=d.rrf_score, rerank_score=float(score),
                channels=d.channels, rank=i + 1, snippet=d.snippet,
            )
            for i, (d, score) in enumerate(zip(docs, scores))
        ]
        ranked.sort(key=lambda d: (-d.rerank_score, d.doc.doc_id))
        return ranked


def build_retrieval_adapters(settings: Settings) -> tuple[Any, Any, Any]:
    """按配置装配 embedder / vector store / reranker，返回 provider 元信息由调用方读取。"""
    if settings.embedding_provider == "bge-m3":
        embedder: Any = BGEM3Embedder(settings.embedding_model, settings.embedding_device)
    else:
        embedder = HashingEmbedder(settings.vector_dim)
        embedder.provider = "hash"

    if settings.vector_store == "pgvector":
        store: Any = PgVectorStore(embedder, settings.database_url)
    else:
        store = InMemoryMilvusStore(embedder)
        store.provider = "memory"

    if settings.reranker_provider == "bge-reranker":
        reranker: Any = CrossEncoderReranker(settings.reranker_model)
    else:
        reranker = BGERerankerAdapter()
        reranker.provider = "heuristic"
    return embedder, store, reranker


def retrieval_providers(embedder: Any, store: Any, reranker: Any) -> dict[str, str]:
    return {
        "embedding": getattr(embedder, "provider", type(embedder).__name__),
        "vector_store": getattr(store, "provider", type(store).__name__),
        "reranker": getattr(reranker, "provider", type(reranker).__name__),
    }
