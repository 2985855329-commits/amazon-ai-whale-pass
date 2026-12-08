"""SP-API 适配器：LWA OAuth + Catalog Items / Listings / Orders / FBA Inventory / Advertising。

仅用标准库实现，凭证缺失时 configured=False，业务同步用例自动回退离线数据集。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ...config import Settings


class SpApiClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._token = ""
        self._expires_at = 0.0

    @property
    def configured(self) -> bool:
        s = self.settings
        return bool(s.sp_api_client_id and s.sp_api_client_secret and s.sp_api_refresh_token)

    def _access_token(self) -> str:
        if self._token and time.time() < self._expires_at:
            return self._token
        if not self.configured:
            raise RuntimeError("SP-API 凭证未配置")
        body = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "refresh_token": self.settings.sp_api_refresh_token,
            "client_id": self.settings.sp_api_client_id,
            "client_secret": self.settings.sp_api_client_secret,
        }).encode("utf-8")
        request = urllib.request.Request(
            self.settings.sp_api_token_url, data=body, method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
        self._token = str(data["access_token"])
        self._expires_at = time.time() + max(60, int(data.get("expires_in", 3600)) - 120)
        return self._token

    def _get(self, path: str, params: dict[str, str] | None = None,
             advertising: bool = False) -> dict[str, Any]:
        token = self._access_token()
        base = self.settings.sp_api_advertising_endpoint if advertising else self.settings.sp_api_endpoint
        url = base.rstrip("/") + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {
            "Accept": "application/json",
            "x-amz-access-token": token,
            "Authorization": f"Bearer {token}",
        }
        request = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload if isinstance(payload, dict) else {}

    def catalog_item(self, asin: str) -> dict[str, Any]:
        return self._get(
            f"/catalog/2022-04-01/items/{urllib.parse.quote(asin)}",
            {"marketplaceIds": self.settings.sp_api_marketplace_id},
        )

    def listings(self, seller_id: str = "") -> dict[str, Any]:
        seller = seller_id or self.settings.sp_api_seller_id
        if not seller:
            raise RuntimeError("SP_API_SELLER_ID 未配置")
        return self._get(
            f"/listings/2021-08-01/items/{urllib.parse.quote(seller)}",
            {"marketplaceIds": self.settings.sp_api_marketplace_id},
        )

    def orders(self, created_after: str, created_before: str = "",
               order_statuses: tuple[str, ...] = ()) -> dict[str, Any]:
        params: dict[str, Any] = {
            "CreatedAfter": created_after,
            "MarketplaceIds": self.settings.sp_api_marketplace_id,
        }
        if created_before:
            params["CreatedBefore"] = created_before
        if order_statuses:
            params["OrderStatuses"] = ",".join(order_statuses)
        return self._get("/orders/v0/orders", params)

    def order_items(self, order_id: str) -> dict[str, Any]:
        return self._get(f"/orders/v0/orders/{urllib.parse.quote(order_id)}/orderItems")

    def order_fulfillment(self, order_id: str) -> dict[str, Any]:
        """履约详情：FBA 订单使用 getFulfillmentPreview 兜底，自配送取配送信息。"""
        return self._get(f"/orders/v0/orders/{urllib.parse.quote(order_id)}/shipment")

    def fba_inventory(self) -> dict[str, Any]:
        return self._get("/fba/inventory/v1/summaries", {
            "granularityType": "Marketplace",
            "granularityId": self.settings.sp_api_marketplace_id,
        })

    def advertising_report(self, profile_id: str, report_type: str = "spCampaigns") -> dict[str, Any]:
        if not profile_id:
            raise RuntimeError("advertising profile_id 未配置")
        return self._get(
            f"/v2/profiles/{urllib.parse.quote(profile_id)}/reports",
            {"reportType": report_type}, advertising=True,
        )


def build_sp_api_client(settings: Settings) -> SpApiClient:
    return SpApiClient(settings)
