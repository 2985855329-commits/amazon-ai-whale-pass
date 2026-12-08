"""意图分类离线评测：逐类 P/R/F1、macro/micro、mAP、与词典代理基线对比。

    python -m training.intent.evaluate_bert \
        --model training/artifacts/intent-bert \
        --data training/intent/data/dev.jsonl \
        --report evals/intent_report.json --baseline-proxy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.common.io_utils import normalize_labels, read_jsonl, text_key
from training.common.labels import INTENT_LABELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="意图分类离线评测")
    parser.add_argument("--model", default="training/artifacts/intent-bert")
    parser.add_argument("--data", required=True, help="评测集 jsonl（含 label/labels）")
    parser.add_argument("--thresholds", default="", help="默认读取模型目录下 thresholds.json")
    parser.add_argument("--report", default="evals/intent_report.json")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--baseline-proxy", action="store_true",
                        help="同时评测 backend 的词典代理分类头，用于对照")
    parser.add_argument("--top-errors", type=int, default=10)
    return parser.parse_args()


def resolve_thresholds(model_dir: Path, explicit: str) -> dict[str, float]:
    path = Path(explicit) if explicit else model_dir / "thresholds.json"
    if not path.exists():
        return {label: 0.5 for label in INTENT_LABELS}
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_label = payload.get("per_label", {})
    return {label: float(per_label.get(label, {}).get("threshold", payload.get("default", 0.5)))
            for label in INTENT_LABELS}


def metrics_at(probs: list[list[float]], gold: list[list[float]],
               thresholds: dict[str, float], top_errors: int) -> dict:
    per_label: dict[str, dict] = {}
    errors: list[dict] = []
    for index, label in enumerate(INTENT_LABELS):
        threshold = thresholds[label]
        tp = fp = fn = tn = 0
        for row_probs, row_gold in zip(probs, gold):
            predicted = row_probs[index] >= threshold
            actual = row_gold[index] >= 0.5
            if predicted and actual:
                tp += 1
            elif predicted:
                fp += 1
            elif actual:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                            "precision": round(precision, 4), "recall": round(recall, 4),
                            "f1": round(f1, 4)}
    avg_precision = sum(item["precision"] for item in per_label.values()) / len(per_label)
    avg_recall = sum(item["recall"] for item in per_label.values()) / len(per_label)
    macro_f1 = sum(item["f1"] for item in per_label.values()) / len(per_label)
    micro_f1 = 0.0
    if avg_precision + avg_recall:
        micro_f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall)

    for row_index, (row_probs, row_gold) in enumerate(zip(probs, gold)):
        predicted = {INTENT_LABELS[i] for i, p in enumerate(row_probs) if p >= thresholds[INTENT_LABELS[i]]}
        actual = {INTENT_LABELS[i] for i, g in enumerate(row_gold) if g >= 0.5}
        if predicted != actual:
            errors.append({"row": row_index, "predicted": sorted(predicted),
                           "actual": sorted(actual), "max_prob": round(max(row_probs), 4)})
    errors.sort(key=lambda item: item["max_prob"])

    return {"per_label": per_label,
            "macro_f1": round(macro_f1, 4),
            "micro_f1": round(micro_f1, 4),
            "avg_precision": round(avg_precision, 4),
            "avg_recall": round(avg_recall, 4),
            "errors": errors[:top_errors],
            "error_count": len(errors)}


def proxy_baseline(rows: list[dict]) -> dict | None:
    """调用 runtime 的词典代理分类头做对照（缺依赖时返回 None）。"""
    try:
        from backend.infrastructure.intent_classifier import FineTunedBertIntentClassifier
        from backend.domain.intent import IntentType
    except Exception as exc:  # pragma: no cover - 仅诊断输出
        print(f"[WARN] 无法加载后端代理分类头：{exc}")
        return None

    classifier = FineTunedBertIntentClassifier()
    correct = 0
    total = 0
    for row in rows:
        gold = set(normalize_labels(row))
        if not gold:
            continue
        prediction = classifier.classify(text_key(row))
        top = {prediction.primary.intent.value} if prediction.scores else set()
        total += 1
        correct += int(top == {IntentType(g).value for g in gold} and len(gold) == 1)
    return {"top1_exact_match": round(correct / total, 4) if total else 0.0, "samples": total}


def main() -> int:
    args = parse_args()
    import numpy as np
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(args.model)
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"未找到模型：{model_dir}。先跑 training.intent.train_bert")

    rows = [row for row in read_jsonl(args.data) if text_key(row) and normalize_labels(row)]
    if not rows:
        raise SystemExit("评测集为空或全部缺标签")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, trust_remote_code=True)
    model.eval()

    import torch

    gold: list[list[float]] = []
    probs: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            encoded = tokenizer([text_key(row) for row in batch], truncation=True,
                                max_length=args.max_length, padding=True, return_tensors="pt")
            logits = model(**encoded).logits
            for row_logits in logits.tolist():
                probs.append([1.0 / (1.0 + np.exp(-value)) for value in row_logits])
            for row in batch:
                gold.append([1.0 if label in normalize_labels(row) else 0.0 for label in INTENT_LABELS])

    thresholds = resolve_thresholds(model_dir, args.thresholds)
    result = metrics_at(probs, gold, thresholds, args.top_errors)
    report = {
        "model": str(model_dir),
        "data": str(args.data),
        "samples": len(rows),
        "macro_f1": result["macro_f1"],
        "micro_f1": result["micro_f1"],
        "per_label": result["per_label"],
        "error_count": result["error_count"],
        "errors": result["errors"],
    }
    if args.baseline_proxy:
        report["baseline_proxy"] = proxy_baseline(rows)

    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"样本 {len(rows)}　macro F1 {report['macro_f1']:.4f}　micro F1 {report['micro_f1']:.4f}")
    for label, item in result["per_label"].items():
        print(f"  {label:<20} P {item['precision']:.3f}  R {item['recall']:.3f}  "
              f"F1 {item['f1']:.3f}  thr {item['threshold']}")
    if report.get("baseline_proxy"):
        print("词典代理基线 top1 命中：", report["baseline_proxy"])
    print(f"报告写入 {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
