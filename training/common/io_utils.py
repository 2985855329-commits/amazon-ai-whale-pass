"""JSONL 读写、标签归一化与分布统计（纯标准库，训练脚本共用）。"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .labels import INTENT_LABELS


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def normalize_labels(row: dict[str, Any]) -> list[str]:
    """兼容 ``label`` 单标签与 ``labels`` 多标签两种写法，去重并保序。"""
    raw = row.get("labels", row.get("label"))
    if raw is None:
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    seen: list[str] = []
    for item in items:
        label = str(item).strip()
        if label and label not in seen:
            seen.append(label)
    return seen


def label_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for row in rows:
        for label in normalize_labels(row):
            counter[label] += 1
    return {label: counter.get(label, 0) for label in INTENT_LABELS}


def text_key(row: dict[str, Any]) -> str:
    return str(row.get("text") or row.get("query") or "").strip()


def split_dataset(rows: list[dict[str, Any]], dev_ratio: float, seed: int = 42) -> tuple[list, list]:
    """按标签分层切分，保证每类在 dev 里都有样本。"""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {label: [] for label in INTENT_LABELS}
    others: list[dict[str, Any]] = []
    for row in rows:
        labels = normalize_labels(row) or []
        if not labels:
            others.append(row)
            continue
        buckets[labels[0]].append(row)

    dev: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    for items in buckets.values():
        rng.shuffle(items)
        cut = max(1, int(len(items) * dev_ratio)) if items else 0
        dev.extend(items[:cut])
        train.extend(items[cut:])
    train.extend(others)
    rng.shuffle(train)
    rng.shuffle(dev)
    return train, dev
