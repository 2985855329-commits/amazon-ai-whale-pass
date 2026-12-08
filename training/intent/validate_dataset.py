"""意图数据集校验：标签合法性、分布、重复、长度与多标签比例。

用法::

    python -m training.intent.validate_dataset training/intent/data/train.jsonl
    python -m training.intent.validate_dataset training/intent/seed_examples.jsonl --min-per-label 3

退出码非 0 表示存在会阻断训练的硬错误（未知标签 / 空文本 / 无标签）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):  # 允许 python training/intent/validate_dataset.py 直接执行
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.common.io_utils import label_distribution, normalize_labels, read_jsonl, text_key
from training.common.labels import INTENT_LABELS, INTENT_GUIDE


def main() -> int:
    parser = argparse.ArgumentParser(description="校验意图分类数据集")
    parser.add_argument("path", help="jsonl 数据路径")
    parser.add_argument("--min-per-label", type=int, default=50, help="每类最少样本数（默认 50）")
    parser.add_argument("--max-len", type=int, default=200, help="文本最大字符数")
    parser.add_argument("--json-out", default="", help="把统计结果写入 JSON")
    args = parser.parse_args()

    rows = read_jsonl(args.path)
    errors: list[str] = []
    warnings: list[str] = []
    seen: dict[str, int] = {}
    lengths: list[int] = []
    multi_label = 0

    for index, row in enumerate(rows, start=1):
        text = text_key(row)
        labels = normalize_labels(row)
        if not text:
            errors.append(f"第 {index} 行：text/query 为空")
            continue
        lengths.append(len(text))
        if len(text) > args.max_len:
            warnings.append(f"第 {index} 行：文本长度 {len(text)} 超过 {args.max_len}，建议截断")
        unknown = [label for label in labels if label not in INTENT_LABELS]
        if unknown:
            errors.append(f"第 {index} 行：未知标签 {unknown}")
        if not labels:
            errors.append(f"第 {index} 行：没有 label/labels")
        if len(labels) > 1:
            multi_label += 1
        seen[text] = seen.get(text, 0) + 1

    duplicates = [text for text, count in seen.items() if count > 1]
    if duplicates:
        warnings.append(f"发现 {len(duplicates)} 条重复文本，例如：{duplicates[0][:30]}")

    distribution = label_distribution(rows)
    empty_labels = [label for label, count in distribution.items() if count == 0]
    thin_labels = [f"{label}({count})" for label, count in distribution.items()
                   if 0 < count < args.min_per_label]
    if empty_labels:
        errors.append(f"以下标签没有任何样本：{empty_labels}")
    if thin_labels:
        warnings.append(f"以下标签样本偏少（<{args.min_per_label}）：{thin_labels}")

    report = {
        "path": str(args.path),
        "total": len(rows),
        "labels": list(INTENT_LABELS),
        "distribution": distribution,
        "multi_label_samples": multi_label,
        "avg_chars": round(statistics.mean(lengths), 1) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
        "duplicates": len(duplicates),
        "errors": errors,
        "warnings": warnings,
    }

    print(f"样本总数：{len(rows)}　多标签样本：{multi_label}　平均长度：{report['avg_chars']} 字")
    print("标签分布：")
    for label, count in distribution.items():
        bar = "█" * min(40, count // max(1, args.min_per_label))
        print(f"  {label:<20} {count:>5}  {INTENT_GUIDE[label]['label']}  {bar}")
    for warning in warnings:
        print(f"[WARN] {warning}")
    for error in errors:
        print(f"[ERROR] {error}")

    if args.json_out:
        target = Path(args.json_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"统计已写入 {target}")

    if errors:
        print("\n校验未通过：请修复 ERROR 后重跑。")
        return 1
    print("\n校验通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
