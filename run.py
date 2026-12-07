"""一键启动：python run.py  ->  http://127.0.0.1:8001

端口可通过环境变量 PORT 覆盖（如 8000）。
"""
from __future__ import annotations

import os

import uvicorn

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8001"))
    print(f"亚马逊智能运营平台启动中 → http://127.0.0.1:{port}")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port, reload=False)
