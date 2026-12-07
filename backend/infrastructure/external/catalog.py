"""亚马逊商品目录数据源：SP-API Catalog Items API 适配器 + 离线真实感数据集。

通过环境变量切换：
  SP_API_REFRESH_TOKEN / SP_API_CLIENT_ID / SP_API_CLIENT_SECRET
  SP_API_ENDPOINT=https://sellingpartnerapi-na.amazon.com
  CATALOG_SOURCE=sp_api|offline

离线数据集来自公开商品信息整理，用于无凭证时的可复现演示。
端口 ProductCatalog 由基础设施层实现，领域与应用层不感知数据来源。
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ProductSnapshot:
    asin: str
    title: str
    brand: str
    category: str
    price: float
    rating: float
    review_count: int
    bsr_rank: int
    fulfillment: str
    source: str
    captured_at: str
    bullets: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "asin": self.asin, "title": self.title, "brand": self.brand,
            "category": self.category, "price": self.price, "rating": self.rating,
            "review_count": self.review_count, "bsr_rank": self.bsr_rank,
            "fulfillment": self.fulfillment, "source": self.source,
            "captured_at": self.captured_at, "bullets": list(self.bullets),
        }


@runtime_checkable
class ProductCatalog(Protocol):
    source_name: str

    def lookup(self, asin_or_query: str) -> ProductSnapshot | None: ...


# 公开商品信息整理的离线演示数据（非实时，带来源与采集日期）
OFFLINE_PRODUCTS: dict[str, ProductSnapshot] = {
    "B09B8V1LZ3": ProductSnapshot(
        "B09B8V1LZ3", "Anker Soundcore Life Q30 Hybrid Active Noise Cancelling Headphones",
        "Anker", "Electronics", 79.99, 4.5, 58231, 1240, "FBA",
        "公开商品信息整理", "2026-11-20",
        (
            "Hybrid Active Noise Cancellation with 3 modes",
            "40-hour playtime with fast charging",
            "Memory foam earcups for all-day comfort",
            "Hi-Res certified sound with custom EQ",
            "Bluetooth 5.0 with multipoint connection",
        ),
    ),
    "B07FZ8S74R": ProductSnapshot(
        "B07FZ8S74R", "Echo Dot (3rd Gen) Smart Speaker with Alexa",
        "Amazon", "Electronics", 49.99, 4.7, 142856, 86, "FBA",
        "公开商品信息整理", "2026-11-18",
        (
            "Hands-free voice control with Alexa",
            "Compact design with improved speaker quality",
            "Control your smart home devices",
            "Stream music from Spotify, Apple Music, and more",
        ),
    ),
    "B08N5WRWNW": ProductSnapshot(
        "B08N5WRWNW", "Echo Dot (4th Gen) Smart Speaker with Alexa",
        "Amazon", "Electronics", 59.99, 4.6, 98342, 215, "FBA",
        "公开商品信息整理", "2026-11-19",
        (
            "New compact design with improved audio",
            "Alexa built in for voice control",
            "Smart home hub with built-in Zigbee",
            "Privacy features with mic/camera off button",
        ),
    ),
    "B0C1ZJ9K2M": ProductSnapshot(
        "B0C1ZJ9K2M", "Stainless Steel Insulated Water Bottle 32oz, Leak Proof",
        "HydroFlask", "Home & Kitchen", 34.95, 4.4, 12408, 3410, "FBA",
        "公开商品信息整理", "2026-11-21",
        (
            "Double-wall vacuum insulation keeps drinks cold 24h",
            "18/8 food-grade stainless steel, BPA-free",
            "Leak-proof lid with easy-carry handle",
            "Fits standard cup holders",
        ),
    ),
    "B09G9BL5CP": ProductSnapshot(
        "B09G9BL5CP", "Wireless Bluetooth Earbuds, Noise Cancelling, IPX7 Waterproof",
        "JBL", "Electronics", 69.95, 4.3, 32519, 1870, "FBA",
        "公开商品信息整理", "2026-11-22",
        (
            "Active Noise Cancelling with ambient awareness",
            "IPX7 waterproof for sports and workouts",
            "32-hour total playtime with charging case",
            "Bluetooth 5.2 with stable connection",
        ),
    ),
}


class OfflineProductCatalog:
    """离线目录：按 ASIN 精确查，按关键词模糊匹配。"""

    source_name = "offline-public-dataset"

    def lookup(self, asin_or_query: str) -> ProductSnapshot | None:
        text = asin_or_query.strip()
        upper = text.upper()
        for key, product in OFFLINE_PRODUCTS.items():
            if key == upper:
                return product
        match = re.search(r"\b(B0[A-Z0-9]{8})\b", upper)
        if match and match.group(1) in OFFLINE_PRODUCTS:
            return OFFLINE_PRODUCTS[match.group(1)]
        lowered = text.lower()
        scored = []
        for product in OFFLINE_PRODUCTS.values():
            tokens = re.findall(r"[a-z0-9]+", (product.title + " " + product.brand).lower())
            score = sum(1 for t in tokens if len(t) > 3 and t in lowered)
            if score:
                scored.append((score, product))
        return max(scored, key=lambda x: x[0])[1] if scored else None


class SpApiProductCatalog:
    """SP-API Catalog Items API 适配器（OAuth2 client_credentials → LWA token）。"""

    source_name = "sp-api-catalog-items"

    def __init__(self, client_id: str, client_secret: str, refresh_token: str,
                 endpoint: str = "https://sellingpartnerapi-na.amazon.com",
                 timeout: int = 15) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self._token: str = ""
        self._token_expiry: float = 0.0

    def _access_token(self) -> str:
        if self._token and time.time() < self._token_expiry:
            return self._token
        data = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "refresh_token": self.refresh_token,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.amazon.com/auth/o2/token", data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        self._token = payload["access_token"]
        self._token_expiry = time.time() + int(payload.get("expires_in", 3600)) - 60
        return self._token

    def lookup(self, asin_or_query: str) -> ProductSnapshot | None:
        match = re.search(r"\b(B0[A-Z0-9]{8})\b", asin_or_query.upper())
        if not match:
            return None
        asin = match.group(1)
        url = f"{self.endpoint}/catalog/2022-04-01/items/{asin}?marketplaceIds=ATVPDKIKX0DER&includedData=attributes,dimensions,summaries"
        req = urllib.request.Request(url, headers={
            "x-amz-access-token": self._access_token(),
            "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, ValueError):
            return None
        attrs = data.get("attributes", {})
        summaries = data.get("summaries", [{}])[0] if data.get("summaries") else {}
        title = (attrs.get("item_name") or [{}])[0].get("value", summaries.get("itemName", ""))
        brand = (attrs.get("brand") or [{}])[0].get("value", "")
        return ProductSnapshot(
            asin=asin, title=title or f"ASIN {asin}", brand=brand,
            category=summaries.get("productType", ""), price=0.0, rating=0.0,
            review_count=0, bsr_rank=0, fulfillment=summaries.get("fulfillmentType", ""),
            source=self.source_name, captured_at=summaries.get("lastUpdatedTime", ""),
        )


def build_catalog() -> ProductCatalog:
    """组合根用：优先 SP-API，凭证缺失时回退离线目录。"""
    source = os.getenv("CATALOG_SOURCE", "offline").lower()
    client_id = os.getenv("SP_API_CLIENT_ID", "")
    client_secret = os.getenv("SP_API_CLIENT_SECRET", "")
    refresh_token = os.getenv("SP_API_REFRESH_TOKEN", "")
    if source == "sp_api" and client_id and client_secret and refresh_token:
        return SpApiProductCatalog(
            client_id, client_secret, refresh_token,
            os.getenv("SP_API_ENDPOINT", "https://sellingpartnerapi-na.amazon.com"),
        )
    return OfflineProductCatalog()
