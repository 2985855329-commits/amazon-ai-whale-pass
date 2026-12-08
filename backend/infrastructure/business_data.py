"""业务数据 SQLite 仓储：商品 / Listing / 广告 / 订单 / FBA 库存 / 运营分析。"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from ..domain.shared import iso


class BusinessDataStore:
    TABLES = ("products", "listings", "ad_metrics", "orders", "fba_inventory",
              "order_fulfillment", "fba_replenishment")

    def __init__(self, db_path: str) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS products (
                    asin TEXT PRIMARY KEY, data TEXT, source TEXT, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS listings (
                    sku TEXT PRIMARY KEY, asin TEXT, title TEXT, bullets TEXT,
                    status TEXT, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS ad_metrics (
                    id TEXT PRIMARY KEY, asin TEXT, campaign TEXT, impressions INTEGER,
                    clicks INTEGER, orders INTEGER, spend REAL, acos REAL, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY, asin TEXT, quantity INTEGER,
                    revenue REAL, status TEXT, purchased_at TEXT, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS fba_inventory (
                    sku TEXT PRIMARY KEY, asin TEXT, available INTEGER,
                    inbound INTEGER, reserved INTEGER, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS order_fulfillment (
                    order_id TEXT PRIMARY KEY, data TEXT, source TEXT, updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS fba_replenishment (
                    sku TEXT PRIMARY KEY, data TEXT, source TEXT, updated_at TEXT
                );
            """)
            self._conn.commit()

    def _execute(self, sql: str, params: tuple = ()) -> None:
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)

    def upsert(self, table: str, key: str, payload: dict[str, Any], source: str = "") -> None:
        if table not in self.TABLES:
            raise ValueError(f"未知业务表: {table}")
        now = iso()
        if table == "products":
            self._execute(
                "INSERT OR REPLACE INTO products VALUES (?,?,?,?)",
                (key, self._json(payload), source or payload.get("source", "offline"), now),
            )
        elif table == "listings":
            self._execute(
                "INSERT OR REPLACE INTO listings VALUES (?,?,?,?,?,?)",
                (key, payload.get("asin", ""), payload.get("title", ""),
                 self._json(payload.get("bullets", [])), payload.get("status", "draft"), now),
            )
        elif table == "ad_metrics":
            self._execute(
                "INSERT OR REPLACE INTO ad_metrics VALUES (?,?,?,?,?,?,?,?,?)",
                (key, payload.get("asin", ""), payload.get("campaign", ""),
                 int(payload.get("impressions", 0)), int(payload.get("clicks", 0)),
                 int(payload.get("orders", 0)), float(payload.get("spend", 0.0)),
                 float(payload.get("acos", 0.0)), now),
            )
        elif table == "orders":
            self._execute(
                "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?)",
                (key, payload.get("asin", ""), int(payload.get("quantity", 1)),
                 float(payload.get("revenue", 0.0)), payload.get("status", "Pending"),
                 payload.get("purchased_at", now), now),
            )
        elif table == "fba_inventory":
            self._execute(
                "INSERT OR REPLACE INTO fba_inventory VALUES (?,?,?,?,?,?)",
                (key, payload.get("asin", ""), int(payload.get("available", 0)),
                 int(payload.get("inbound", 0)), int(payload.get("reserved", 0)), now),
            )
        elif table == "order_fulfillment":
            self._execute(
                "INSERT OR REPLACE INTO order_fulfillment VALUES (?,?,?,?)",
                (key, self._json(payload), source or "offline", now),
            )
        else:
            self._execute(
                "INSERT OR REPLACE INTO fba_replenishment VALUES (?,?,?,?)",
                (key, self._json(payload), source or "offline", now),
            )

    def list(self, table: str, limit: int = 100) -> list[dict[str, Any]]:
        if table not in self.TABLES:
            raise ValueError(f"未知业务表: {table}")
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM {table} LIMIT ?", (limit,)).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            if table == "products":
                item = {**json.loads(item.pop("data") or "{}"),
                        "source": item["source"], "updated_at": item["updated_at"]}
            elif table == "listings":
                item["bullets"] = json.loads(item["bullets"] or "[]")
            elif table in ("order_fulfillment", "fba_replenishment"):
                item = {**json.loads(item.pop("data") or "{}"),
                        "source": item["source"], "updated_at": item["updated_at"]}
            result.append(item)
        return result

    def analytics(self) -> dict[str, Any]:
        with self._lock:
            product_count = self._conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
            listing_count = self._conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
            order_stats = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(quantity),0), COALESCE(SUM(revenue),0) FROM orders"
            ).fetchone()
            ad_stats = self._conn.execute(
                "SELECT COALESCE(SUM(spend),0), COALESCE(SUM(orders),0), "
                "COALESCE(SUM(impressions),0), COALESCE(SUM(clicks),0) FROM ad_metrics"
            ).fetchone()
            inventory = self._conn.execute(
                "SELECT COALESCE(SUM(available),0), COALESCE(SUM(inbound),0) FROM fba_inventory"
            ).fetchone()
        spend, ad_orders, impressions, clicks = [float(x) for x in ad_stats]
        fulfillment = self.list("order_fulfillment", 1000)
        replenishment = self.list("fba_replenishment", 1000)
        late = sum(1 for row in fulfillment if row.get("late"))
        tracked = sum(1 for row in fulfillment if row.get("tracking_no"))
        low_stock = [row for row in replenishment
                     if float(row.get("days_of_cover", 99)) <= float(row.get("lead_time", 0)) + 7]
        return {
            "late_rate": round(late / max(1, len(fulfillment)), 4),
            "valid_tracking_rate": round(tracked / max(1, len(fulfillment)), 4),
            "fulfillment_exceptions": sum(1 for row in fulfillment if row.get("exception")),
            "stockout_risk_skus": len(low_stock),
            "avg_days_of_cover": round(
                sum(float(row.get("days_of_cover", 0)) for row in replenishment)
                / max(1, len(replenishment)), 1),
            "products": product_count,
            "listings": listing_count,
            "orders": int(order_stats[0]),
            "units_sold": int(order_stats[1]),
            "revenue": round(float(order_stats[2]), 2),
            "ad_spend": round(spend, 2),
            "ad_orders": int(ad_orders),
            "impressions": int(impressions),
            "clicks": int(clicks),
            "acos": round(spend / max(1.0, float(order_stats[2])), 4),
            "ctr": round(clicks / max(1.0, impressions), 4),
            "fba_available": int(inventory[0]),
            "fba_inbound": int(inventory[1]),
        }

    def seed(self, products: dict[str, Any]) -> int:
        count = 0
        for asin, product in products.items():
            data = product.as_dict() if hasattr(product, "as_dict") else dict(product)
            self.upsert("products", asin, data, data.get("source", "offline"))
            sku = f"SKU-{asin}"
            self.upsert("listings", sku, {
                "asin": asin, "title": data.get("title", ""),
                "bullets": data.get("bullets", []), "status": "published",
            })
            seed = sum(ord(c) for c in asin) % 7
            self.upsert("ad_metrics", f"AD-{asin}", {
                "asin": asin, "campaign": "auto-generic", "impressions": 12000 + seed * 830,
                "clicks": 380 + seed * 24, "orders": 28 + seed * 3,
                "spend": round(180 + seed * 21, 2), "acos": round(0.18 + seed * 0.02, 3),
            })
            self.upsert("orders", f"ORDER-{asin}", {
                "asin": asin, "quantity": 6 + seed, "revenue": round(data.get("price", 0) * (6 + seed), 2),
                "status": "Shipped", "purchased_at": iso(),
            })
            self.upsert("fba_inventory", sku, {
                "sku": sku, "asin": asin, "available": 120 + seed * 13,
                "inbound": 48 + seed * 5, "reserved": 6 + seed,
            })
            order_id = f"ORDER-{asin}"
            self.upsert("order_fulfillment", order_id, {
                "order_id": order_id, "asin": asin, "sku": sku,
                "status": "Delivered" if seed % 3 else "Shipped",
                "fulfillment_status": "FBA", "carrier": "Amazon Logistics",
                "tracking_no": f"TBA{322 + seed * 17}{410 + seed * 23}936",
                "shipped_at": iso(), "eta_days": 3 + seed % 3,
                "late": seed % 5 == 0, "exception": seed % 7 == 0,
                "exception_type": "地址异常" if seed % 7 == 0 else "",
            })
            velocity = 8 + seed
            available = 120 + seed * 13
            self.upsert("fba_replenishment", sku, {
                "sku": sku, "asin": asin, "sales_velocity": velocity,
                "available": available, "inbound": 48 + seed * 5,
                "days_of_cover": round(available / velocity, 1),
                "lead_time": 21 + seed % 7, "safety_stock": 90,
                "reorder_point": velocity * (21 + seed % 7) + 90,
                "suggested_qty": max(0, velocity * 45 - available - 48),
            })
            count += 1
        return count

    def close(self) -> None:
        self._conn.close()
