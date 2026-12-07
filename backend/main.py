"""FastAPI 应用入口：装配路由、CORS 与前端静态资源。"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .bootstrap import container
from .config import settings
from .interfaces.http.api import router
from .interfaces.http.middleware import TenantAuthMiddleware

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="DDD 四层架构 · RAG + Multi-Agent 跨境电商 AI 运营平台",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(TenantAuthMiddleware, settings=settings)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.container = container
app.include_router(router)


@app.get("/health", include_in_schema=False)
def root_health():
    return {"status": "ok", "service": settings.app_name, "version": settings.app_version}

if FRONTEND_DIR.exists():
    # 根级静态托管：前端用相对路径引用资源，http 服务与离线双击打开均可工作
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
