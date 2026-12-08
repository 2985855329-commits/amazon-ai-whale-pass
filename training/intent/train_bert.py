"""BERT 多标签意图分类微调。

    python -m training.intent.train_bert \
        --train training/intent/data/train.jsonl \
        --dev training/intent/data/dev.jsonl \
        --model bert-base-chinese \
        --out training/artifacts/intent-bert

产物目录：
  config.json / model.safetensors / tokenizer 文件（供 backend 的 BertIntentClassifier 加载）
  thresholds.json（每类独立阈值，来自 dev 集 F1 扫描）
  metrics.json（micro/macro F1、mAP、每类 P/R/F1）

不下载模型也能先跑 ``--dry-run`` 验证数据与切分。
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.common.io_utils import label_distribution, normalize_labels, read_jsonl, split_dataset, text_key
from training.common.labels import INTENT_LABELS, labels_to_vector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BERT 多标签意图分类微调")
    parser.add_argument("--train", required=True, help="训练集 jsonl")
    parser.add_argument("--dev", default="", help="验证集 jsonl；留空则按 --dev-ratio 从训练集分层切分")
    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--model", default="bert-base-chinese", help="基座（也可用 hfl/chinese-roberta-wwm-ext）")
    parser.add_argument("--out", default="training/artifacts/intent-bert")
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--no-fp16", action="store_true", help="关闭混合精度（CPU 或旧显卡）")
    parser.add_argument("--threshold-sweep", action="store_true", default=True,
                        help="在 dev 上逐类扫描阈值（默认开启）")
    parser.add_argument("--dry-run", action="store_true", help="只做数据校验与切分统计，不加载模型")
    return parser.parse_args()


def build_records(rows: list[dict]) -> list[dict]:
    records: list[dict] = []
    for row in rows:
        text = text_key(row)
        labels = normalize_labels(row)
        if not text or not labels:
            continue
        records.append({"text": text, "labels": labels,
                        "vector": labels_to_vector(labels)})
    return records


def tokenize_records(records: list[dict], tokenizer, max_length: int) -> list[dict]:
    features: list[dict] = []
    for record in records:
        encoded = tokenizer(record["text"], truncation=True, max_length=max_length)
        encoded["labels"] = record["vector"]
        features.append(encoded)
    return features


def tune_thresholds(probs: list[list[float]], gold: list[list[float]]) -> dict[str, dict]:
    """逐类扫描阈值，最大化该类 F1；样本过少时退回 0.5。"""
    result: dict[str, dict] = {}
    for index, label in enumerate(INTENT_LABELS):
        best = {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0}
        for step in range(5, 96, 5):
            threshold = step / 100.0
            tp = fp = fn = 0
            for row_probs, row_gold in zip(probs, gold):
                predicted = row_probs[index] >= threshold
                actual = row_gold[index] >= 0.5
                if predicted and actual:
                    tp += 1
                elif predicted and not actual:
                    fp += 1
                elif actual and not predicted:
                    fn += 1
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            if f1 > best["f1"]:
                best = {"threshold": round(threshold, 2), "f1": round(f1, 4),
                        "precision": round(precision, 4), "recall": round(recall, 4)}
        result[label] = best
    return result


def _supported_training_kwargs(kwargs: dict) -> dict:
    """兼容 transformers 4.3x / 4.4x+ 的参数改名（evaluation_strategy ↔ eval_strategy）。"""
    from transformers import TrainingArguments

    supported = set(inspect.signature(TrainingArguments.__init__).parameters)
    return {key: value for key, value in kwargs.items() if key in supported}


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.train)
    if args.dev:
        train_rows, dev_rows = rows, read_jsonl(args.dev)
    else:
        train_rows, dev_rows = split_dataset(rows, args.dev_ratio, args.seed)

    print(f"训练样本 {len(train_rows)}，验证样本 {len(dev_rows)}")
    print("训练集分布：", json.dumps(label_distribution(train_rows), ensure_ascii=False))

    if args.dry_run:
        print("dry-run：数据可用，未加载模型。")
        return 0

    import numpy as np
    import torch
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    train_records = build_records(train_rows)
    dev_records = build_records(dev_rows)
    if not dev_records:
        raise SystemExit("验证集为空：请提供 --dev 或放宽 --dev-ratio")

    class IntentDataset(torch.utils.data.Dataset):
        def __init__(self, features: list[dict]) -> None:
            self.features = features

        def __len__(self) -> int:
            return len(self.features)

        def __getitem__(self, index: int) -> dict:
            return self.features[index]

    train_features = tokenize_records(train_records, tokenizer, args.max_length)
    dev_features = tokenize_records(dev_records, tokenizer, args.max_length)
    dev_gold = [record["vector"] for record in dev_records]

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(INTENT_LABELS),
        problem_type="multi_label_classification",
        id2label={i: label for i, label in enumerate(INTENT_LABELS)},
        label2id={label: i for i, label in enumerate(INTENT_LABELS)},
        trust_remote_code=True,
    )

    def compute_metrics(eval_pred) -> dict:
        logits, gold = eval_pred
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = (probs >= 0.5).astype(int)
        gold_arr = np.asarray(gold, dtype=int)
        tp = int(((preds == 1) & (gold_arr == 1)).sum())
        fp = int(((preds == 1) & (gold_arr == 0)).sum())
        fn = int(((preds == 0) & (gold_arr == 1)).sum())
        micro_p = tp / (tp + fp) if tp + fp else 0.0
        micro_r = tp / (tp + fn) if tp + fn else 0.0
        micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
        return {"micro_precision": micro_p, "micro_recall": micro_r, "micro_f1": micro_f1}

    training_kwargs = {
        "output_dir": str(Path(args.out) / "_checkpoints"),
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size * 2,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "logging_steps": 20,
        "save_total_limit": 2,
        "seed": args.seed,
        "load_best_model_at_end": True,
        "metric_for_best_model": "micro_f1",
        "greater_is_better": True,
        "report_to": [],
        "fp16": (not args.no_fp16) and torch.cuda.is_available(),
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
    }
    if "eval_strategy" not in inspect.signature(TrainingArguments.__init__).parameters:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**_supported_training_kwargs(training_kwargs)),
        train_dataset=IntentDataset(train_features),
        eval_dataset=IntentDataset(dev_features),
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    eval_metrics = trainer.evaluate()
    print("验证集指标：", json.dumps(eval_metrics, ensure_ascii=False, indent=2))

    # --- dev 集逐类阈值扫描 ---
    predictions = trainer.predict(IntentDataset(dev_features))
    probs = (1.0 / (1.0 + np.exp(-predictions.predictions))).tolist()
    thresholds = tune_thresholds(probs, dev_gold) if args.threshold_sweep else {
        label: {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0}
        for label in INTENT_LABELS
    }
    macro_f1 = sum(item["f1"] for item in thresholds.values()) / len(thresholds)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "thresholds.json").write_text(json.dumps({
        "labels": list(INTENT_LABELS),
        "default": 0.5,
        "per_label": thresholds,
        "macro_f1": round(macro_f1, 4),
        "base_model": args.model,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps({
        "trainer_eval": {k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        "macro_f1_at_tuned_threshold": round(macro_f1, 4),
        "per_label_threshold": thresholds,
        "train_size": len(train_features),
        "dev_size": len(dev_features),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"已保存模型与阈值到 {out_dir}，macro F1（调参后）= {macro_f1:.4f}")
    print("下一步：python -m training.intent.evaluate_bert --model", out_dir, "--data", args.dev or args.train)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
