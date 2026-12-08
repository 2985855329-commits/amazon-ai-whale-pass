"""把微调后的意图模型导出为 ONNX，供 CPU 推理（延迟通常比 PyTorch 低 30%~50%）。

    python -m training.intent.export_onnx --model training/artifacts/intent-bert \
        --out training/artifacts/intent-bert-onnx

导出后把 ``INTENT_MODEL_PATH`` 指向目录即可，后端会自动识别 model.onnx。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    parser = argparse.ArgumentParser(description="导出意图分类模型为 ONNX")
    parser.add_argument("--model", default="training/artifacts/intent-bert")
    parser.add_argument("--out", default="training/artifacts/intent-bert-onnx")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(args.model)
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"未找到模型：{model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, trust_remote_code=True)
    model.eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = tokenizer("亚马逊 listing 合规校验", return_tensors="pt",
                      max_length=args.max_length, truncation=True, padding="max_length")
    inputs = (dummy["input_ids"], dummy["attention_mask"])

    legacy_kwargs = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                      "attention_mask": {0: "batch", 1: "sequence"},
                      "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )
    target = out_dir / "model.onnx"
    try:
        torch.onnx.export(model, inputs, str(target), dynamo=False, **legacy_kwargs)
    except TypeError:
        # 旧版本 torch 无 dynamo 参数
        torch.onnx.export(model, inputs, str(target), **legacy_kwargs)

    tokenizer.save_pretrained(str(out_dir))
    thresholds = model_dir / "thresholds.json"
    if thresholds.exists():
        (out_dir / "thresholds.json").write_text(thresholds.read_text(encoding="utf-8"),
                                                 encoding="utf-8")
    (out_dir / "onnx_meta.json").write_text(json.dumps({
        "opset": args.opset,
        "max_length": args.max_length,
        "labels": list(model.config.id2label.values()),
        "source_model": str(model_dir),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已导出 {target}（{target.stat().st_size / 1024 / 1024:.1f} MB）")
    print("设置 INTENT_PROVIDER=bert、INTENT_MODEL_PATH=", out_dir, sep="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
