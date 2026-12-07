"""API Key 权限校验与租户隔离中间件。"""
from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


class TenantAuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, settings) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.settings = settings
        self.keys: dict[str, str] = {}
        for item in settings.api_keys.split(","):
            if ":" in item:
                key, tenant = item.split(":", 1)
                if key.strip() and tenant.strip():
                    self.keys[key.strip()] = tenant.strip()

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        enforce = path.startswith("/api/v1/") and path != "/api/v1/health"
        if not enforce:
            request.state.tenant_id = request.headers.get(self.settings.tenant_header, "default")
            return await call_next(request)

        if not self.settings.auth_enabled:
            request.state.tenant_id = request.headers.get(
                self.settings.tenant_header, "default"
            )
            return await call_next(request)

        api_key = request.headers.get("x-api-key", "")
        tenant = self.keys.get(api_key)
        if tenant is None:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API Key"})
        claimed = request.headers.get(self.settings.tenant_header, "")
        if claimed and claimed != tenant:
            return JSONResponse(status_code=403, content={"detail": "Tenant mismatch"})
        request.state.tenant_id = tenant
        return await call_next(request)
