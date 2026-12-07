"""Redis 多级缓存适配器：L1/L3 走 Redis，L2 语义缓存在进程内保留向量索引。"""
from __future__ import annotations

import json
import math
from typing import Any

from ..domain.memory import ICacheStore
from .persistence import InMemoryAICache


class RedisCacheStore(ICacheStore):
    def __init__(self, url: str, capacity: int = 64, ttl_seconds: int = 1800,
                 prefix: str = "aiops") -> None:
        self.prefix = prefix
        self.capacity = capacity
        self.ttl = ttl_seconds
        self.hits = {"L1_exact": 0, "L2_semantic": 0, "L3_result": 0}
        self.misses = 0
        self.level = ""
        self._l2: list[tuple[list[float], dict]] = []
        self._client: Any = None
        self._fallback = InMemoryAICache(capacity, ttl_seconds)
        if url:
            try:
                import redis  # type: ignore

                client = redis.from_url(url, decode_responses=True)
                client.ping()
                self._client = client
            except Exception:
                self._client = None

    @property
    def provider(self) -> str:
        return "redis" if self._client else "memory-fallback"

    def _key(self, key: str) -> str:
        return f"{self.prefix}:exact:{key}"

    def get_exact(self, key: str) -> dict | None:
        if self._client is None:
            return self._fallback.get_exact(key)
        raw = self._client.get(self._key(key))
        if raw:
            self.hits["L1_exact"] += 1
            self.level = "L1_exact"
            return json.loads(raw)
        self.misses += 1
        return None

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def get_semantic(self, vector: list[float], threshold: float) -> dict | None:
        if self._client is None:
            return self._fallback.get_semantic(vector, threshold)
        best, best_score = None, 0.0
        for vec, value in self._l2:
            score = self._cosine(vec, vector)
            if score > best_score:
                best, best_score = value, score
        if best is not None and best_score >= threshold:
            self.hits["L2_semantic"] += 1
            self.level = "L2_semantic"
            return best
        return None

    def put(self, key: str, vector: list[float], value: dict) -> None:
        if self._client is None:
            self._fallback.put(key, vector, value)
            return
        self._client.setex(self._key(key), self.ttl, json.dumps(value, ensure_ascii=False, default=str))
        self._l2.append((vector, value))
        self._l2 = self._l2[-self.capacity:]

    def stats(self) -> dict:
        if self._client is None:
            return {**self._fallback.stats(), "provider": self.provider}
        total = sum(self.hits.values())
        return {
            "provider": self.provider,
            "size_l2": len(self._l2),
            "hits": dict(self.hits), "misses": self.misses,
            "last_level": self.level,
            "hit_rate": round(total / max(1, total + self.misses), 3),
            "ttl_seconds": self.ttl,
        }


def build_cache_store(settings: Any) -> ICacheStore:
    if settings.cache_backend == "redis" and settings.redis_url:
        return RedisCacheStore(settings.redis_url, settings.cache_l1_capacity,
                               settings.cache_l3_ttl_seconds)
    return InMemoryAICache(settings.cache_l1_capacity, settings.cache_l3_ttl_seconds)
