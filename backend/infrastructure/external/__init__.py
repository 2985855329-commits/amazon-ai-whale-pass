"""外部服务适配器：亚马逊 SP-API、广告 API、ERP 等。"""
from .catalog import (
    OfflineProductCatalog, ProductCatalog, ProductSnapshot, SpApiProductCatalog, build_catalog,
)

__all__ = [
    "OfflineProductCatalog", "ProductCatalog", "ProductSnapshot",
    "SpApiProductCatalog", "build_catalog",
]
