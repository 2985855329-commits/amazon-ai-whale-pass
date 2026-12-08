"""Qwen3 LoRA / PEFT 指令微调（prompt 段 label 遮蔽 + chat template 一致性）。

    python -m training.lora.train_lora \
        --model Qwen/Qwen3-14B \
        --data training/lora/data/sft.jsonl \
        --out training/artifacts/qwen3-lora-ops \
        --epochs 2 --batch-size 1 --grad-accum 8 --max-length 1024 --bf16

显存参考（max-length=1024, grad-accum=8）：
  14B + 4bit(QLoRA) ≈ 16~20G；14B + bf16 LoRA ≈ 40G；8B 可减半。
  显存不足依次尝试：--4bit → --max-length 768 → --lora-r 8。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.common.chat_format import IGNORE_INDEX, encode_supervised
from training.common.io_utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3 LoRA 指令微调")
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--data", default="training/lora/data/sft.jsonl")
    parser.add_argument("--out", default="training/artifacts/qwen3-lora-ops")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="all-linear",
                        help="all-linear 或逗号分隔（q_proj,k_proj,v_proj,o_proj）")
    parser.add_argument("--4bit", dest="load_4bit", action="store_true", help="QLoRA 4bit 量化加载")
    parser.add_argument("--bf16", dest="bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--max-steps", type=int, default=-1, help="调试用，-1 表示跑满 epoch")
    parser.add_argument("--dry-run", action="store_true", help="只校验数据与样本长度，不加载模型")
    return parser.parse_args()


def load_records(path: str) -> list[list[dict[str, str]]]:
    rows = read_jsonl(path)
    conversations: list[list[dict[str, str]]] = []
    for row in rows:
        messages = row.get("messages") or []
        if len(messages) >= 3 and messages[-1].get("role") == "assistant":
            conversations.append(messages)
    return conversations


def estimate_tokens(tokenizer, conversations: list[list[dict]], max_length: int) -> dict:
    lengths = []
    over = 0
    for messages in conversations:
        encoded = encode_supervised(tokenizer, messages, max_length=max_length)
        lengths.append(len(encoded["input_ids"]))
        over += int(len(encoded["input_ids"]) >= max_length)
    return {"samples": len(lengths),
            "avg_tokens": round(sum(lengths) / len(lengths), 1) if lengths else 0,
            "max_tokens": max(lengths) if lengths else 0,
            "truncated": over}


def main() -> int:
    args = parse_args()
    conversations = load_records(args.data)
    if not conversations:
        raise SystemExit(f"{args.data} 里没有合法的 messages 样本，先跑 build_sft_dataset")

    if args.dry_run:
        print(f"样本 {len(conversations)} 条（dry-run 只做结构校验）")
        print("首条消息角色：", [m["role"] for m in conversations[0]])
        print("首条 assistant 长度：", len(conversations[0][-1]["content"]))
        return 0

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("token 长度统计：", json.dumps(estimate_tokens(tokenizer, conversations, args.max_length),
                                          ensure_ascii=False))

    model_kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["dtype"] = torch.bfloat16 if args.bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.config.use_cache = False
    if args.load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    targets = args.target_modules
    target_modules = None
    if targets not in ("all-linear", "auto", ""):
        target_modules = [item.strip() for item in targets.split(",") if item.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules or "all-linear",
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数 {trainable:,} / {total:,}（{trainable / total * 100:.3f}%）")

    class SftDataset(torch.utils.data.Dataset):
        def __init__(self, conversations: list[list[dict]]) -> None:
            self.rows = [encode_supervised(tokenizer, messages, args.max_length)
                         for messages in conversations]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict:
            return self.rows[index]

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=None, padding=True,
        label_pad_token_id=IGNORE_INDEX, pad_to_multiple_of=8,
    )

    import inspect
    supported = set(inspect.signature(TrainingArguments.__init__).parameters)
    kwargs = {
        "output_dir": str(Path(args.out) / "_checkpoints"),
        "num_train_epochs": args.epochs,
        "learning_rate": args.lr,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "gradient_checkpointing": True,
        "logging_steps": 10,
        "save_steps": 200,
        "save_total_limit": 2,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "bf16": args.bf16,
        "fp16": not args.bf16,
        "report_to": [],
        "optim": "paged_adamw_8bit" if args.load_4bit else "adamw_torch",
        "max_steps": args.max_steps,
        "remove_unused_columns": False,
        "dataloader_pin_memory": False,
    }
    trainer = Trainer(
        model=model,
        args=TrainingArguments(**{k: v for k, v in kwargs.items() if k in supported}),
        train_dataset=SftDataset(conversations),
        data_collator=collator,
    )
    trainer.train()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "train_config.json").write_text(json.dumps({
        "base_model": args.model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules or "all-linear",
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "load_4bit": args.load_4bit,
        "samples": len(conversations),
        "trainable_params": trainable,
        "total_params": total,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"LoRA 适配器已保存到 {out_dir}")
    print("下一步：python -m training.lora.eval_compare --model", args.model,
          "--adapter", out_dir, "--prompts training/lora/data/eval.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
