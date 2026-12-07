"""远程大模型适配器：OpenAI 兼容 /chat/completions（DeepSeek / Qwen / vLLM / OpenAI）。

支持：
- Function Calling（tools / tool_calls 双向协议）
- 指数退避重试（429 / 5xx / 网络抖动）
- 工具回执多轮对话（messages 由 LangGraph 节点维护）
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from ..domain.intent import INTENT_META
from .function_calling import parse_tool_calls
from .llm import GenerationRequest, GenerationResult

SYSTEM_PROMPT = (
    "你是亚马逊运营助手。仅依据提供的证据与工具回执作答，输出结构："
    "结论速览 / 依据与口径（用 [1][2] 引用证据编号）/ 处置建议 / 风险与人工审批。"
    "需要外部事实时必须调用工具，禁止臆造政策、ACoS、评分与禁词结论；"
    "不得输出夸大宣传或侵权内容。高风险动作必须提示人工复核。"
)

_RETRYABLE_HTTP = {429, 500, 502, 503, 504}


class RemoteLLMAdapter:
    """OpenAI 兼容协议实现，仅依赖标准库 urllib。"""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 30,
                 max_retries: int = 2, retry_backoff: float = 0.6,
                 temperature: float = 0.3, max_tokens: int = 1600) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.last_error = ""

    def _build_messages(self, req: GenerationRequest) -> list[dict[str, str]]:
        labels = "、".join(INTENT_META[i].label for i in req.intents)
        evidence = "\n".join(
            f"[{i + 1}] {e.doc.title}（{e.doc.source}，{e.doc.updated_at}）{e.doc.content[:400]}"
            for i, e in enumerate(req.evidence[:6])
        ) or "（本轮无召回证据）"
        agent_sections = "\n".join(f"- {label}：{text}" for label, text in req.agent_sections[:3])
        user_prompt = (
            f"用户问题：{req.query}\n"
            f"识别意图：{labels}\n"
            f"检索策略：{req.strategy}，综合置信度 {req.confidence:.2f}\n"
            f"历史上下文：{req.session_context or '无'}\n\n"
            f"证据：\n{evidence}\n\n"
            f"Agent 协同结论：\n{agent_sections or '无'}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    def generate(self, req: GenerationRequest, tools: list[dict[str, Any]] | None = None,
                 tool_choice: str = "auto",
                 messages: list[dict[str, Any]] | None = None) -> GenerationResult:
        conversation = messages or self._build_messages(req)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": conversation,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                choice = data["choices"][0]
                message = choice.get("message") or {}
                answer = str(message.get("content") or "").strip()
                calls = parse_tool_calls(message)
                usage = data.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens") or len(str(conversation)) // 2)
                completion_tokens = int(usage.get("completion_tokens") or len(answer) // 2)
                finish_reason = choice.get("finish_reason") or ("tool_calls" if calls else "stop")
                self.last_error = ""
                return GenerationResult(
                    answer=answer,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    model=self.model,
                    finish_reason=finish_reason,
                    tool_calls=calls,
                )
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in _RETRYABLE_HTTP or attempt >= self.max_retries:
                    break
            except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
            time.sleep(self.retry_backoff * (2 ** attempt))

        self.last_error = str(last_exc or "未知错误")
        raise RuntimeError(
            f"远程 LLM 调用失败（重试 {self.max_retries} 次）: {self.last_error}"
        ) from last_exc
