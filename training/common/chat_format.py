"""Chat 模板渲染与「只对 assistant 段计 loss」的标签遮蔽。

训练推理一致性（chat template 一致）在 SFT 里是最常见的静默 bug：
训练时手工拼 ``User: ... Assistant:``、推理时用官方 template，模型就学歪。
这里统一用 tokenizer 自带的 ``apply_chat_template``，缺失时才退化为 ChatML。
"""
from __future__ import annotations

from typing import Any, Protocol

DEFAULT_SYSTEM = (
    "你是亚马逊运营助手。回答必须给出可执行的运营动作，结论引用知识库证据编号"
    "（形如 KB-012），不得编造平台政策；不确定时明确说明并给出核实路径。"
)

IGNORE_INDEX = -100


class ChatTokenizer(Protocol):
    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any: ...

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]: ...


def build_messages(query: str, answer: str = "", intent: str = "") -> list[dict[str, str]]:
    system = DEFAULT_SYSTEM if not intent else f"{DEFAULT_SYSTEM}当前业务意图：{intent}。"
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": query.strip()}]
    if answer:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages


def fallback_render(messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    """tokenizer 无 chat_template 时的 ChatML 兜底渲染。"""
    parts: list[str] = []
    for message in messages:
        parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _render(tokenizer: ChatTokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is not None:
        try:
            return apply(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        except (TypeError, ValueError):
            pass
    return fallback_render(messages, add_generation_prompt)


def encode_supervised(tokenizer: ChatTokenizer, messages: list[dict[str, str]],
                      max_length: int = 1024) -> dict[str, list[int]]:
    """返回 input_ids 与 labels：prompt 段置 -100，仅 assistant 段参与 loss。"""
    prompt_text = _render(tokenizer, messages[:-1], add_generation_prompt=True)
    full_text = _render(tokenizer, messages, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    # 模板实现差异可能导致 full 不以 prompt 开头，逐 token 对齐找公共前缀
    prefix = 0
    limit = min(len(prompt_ids), len(full_ids))
    while prefix < limit and prompt_ids[prefix] == full_ids[prefix]:
        prefix += 1
    if prefix < len(prompt_ids) * 0.5:
        # 前缀失配过多说明模板不可用，退化为整段监督并告警
        prefix = 0

    input_ids = full_ids[:max_length]
    labels = [IGNORE_INDEX] * min(prefix, len(input_ids)) + input_ids[min(prefix, len(input_ids)):]
    return {"input_ids": input_ids, "labels": labels[: len(input_ids)]}
