"""Celery 异步任务适配器：未配置 Broker 时同步执行，保证本地零依赖可运行。"""
from __future__ import annotations

from typing import Any, Callable

TASK_REGISTRY: dict[str, Callable[[dict], Any]] = {}


def register_task(name: str) -> Callable:
    def decorator(func: Callable[[dict], Any]) -> Callable[[dict], Any]:
        TASK_REGISTRY[name] = func
        return func
    return decorator


class TaskDispatcher:
    def __init__(self, broker_url: str = "", result_backend: str = "") -> None:
        self.app: Any = None
        if broker_url:
            try:
                from celery import Celery  # type: ignore

                self.app = Celery(
                    "amazon_ai_ops", broker=broker_url,
                    backend=result_backend or broker_url,
                )
                self.app.conf.task_ignore_result = not result_backend
            except Exception:
                self.app = None

    @property
    def provider(self) -> str:
        return "celery" if self.app else "sync-fallback"

    def delay(self, name: str, payload: dict) -> dict[str, Any]:
        if name not in TASK_REGISTRY:
            raise ValueError(f"未注册任务: {name}")
        if self.app is not None:
            result = self.app.send_task(name, args=[payload])
            return {"provider": "celery", "task_id": result.id, "status": "PENDING"}
        result = TASK_REGISTRY[name](payload)
        return {"provider": "sync-fallback", "result": result, "status": "SUCCESS"}
