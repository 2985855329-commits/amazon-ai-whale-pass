"""把 Badcase 回流记录转成 SFT 指令集与对照评测集。

输入：运营/用户反馈导出的 badcase jsonl（字段见 raw_badcases.example.jsonl）
输出：
  sft.jsonl    —— {"messages":[{system},{user},{assistant}]}，一行一条，直接喂 train_lora
  eval.jsonl   —— {"query","reference","doc_ids","intent"}，供 eval_compare 做基座对照

    python -m training.lora.build_sft_dataset \
        --input training/lora/raw_badcases.jsonl \
        --sft-out training/lora/data/sft.jsonl \
        --eval-out training/lora/data/eval.jsonl
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.common.chat_format import build_messages
from training.common.io_utils import read_jsonl, write_jsonl

PLACEHOLDERS = {"", "（待人工标注标准答案）", "(待人工标注标准答案)", "待补充", "TODO"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Badcase → SFT 指令集")
    parser.add_argument("--input", required=True, help="badcase jsonl")
    parser.add_argument("--sft-out", default="training/lora/data/sft.jsonl")
    parser.add_argument("--eval-out", default="", help="留空则不产出评测集")
    parser.add_argument("--system", default="", help="覆盖默认 system prompt")
    parser.add_argument("--min-chars", type=int, default=20, help="答案过短视为未标注，跳过")
    parser.add_argument("--dedupe", action="store_true", default=True, help="按 query 去重")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.input)

    sft_rows: list[dict] = []
    eval_rows: list[dict] = []
    skipped: Counter[str] = Counter()
    seen: set[str] = set()

    for row in rows:
        query = str(row.get("query") or row.get("text") or "").strip()
        answer = str(row.get("expected_answer") or row.get("output") or "").strip()
        intent = str(row.get("intent") or row.get("intent_hint") or "").strip()
        if not query:
            skipped["缺 query"] += 1
            continue
        if answer.strip() in PLACEHOLDERS or len(answer) < args.min_chars:
            skipped["答案缺失或过短（未人工标注）"] += 1
            continue
        if args.dedupe:
            key = query.lower()
            if key in seen:
                skipped["query 重复"] += 1
                continue
            seen.add(key)

        messages = build_messages(query, answer, intent)
        if args.system:
            messages[0]["content"] = args.system
        sft_rows.append({"messages": messages, "intent": intent,
                         "feedback_type": row.get("feedback_type", ""),
                         "source": row.get("case_id", "")})
        if args.eval_out:
            eval_rows.append({"query": query, "reference": answer, "intent": intent,
                              "doc_ids": row.get("doc_ids") or row.get("expected_doc_ids") or []})

    write_jsonl(args.sft_out, sft_rows)
    print(f"SFT 样本 {len(sft_rows)} 条 → {args.sft_out}")
    if args.eval_out:
        write_jsonl(args.eval_out, eval_rows)
        print(f"对照评测集 {len(eval_rows)} 条 → {args.eval_out}")

    if skipped:
        print("跳过统计：")
        for reason, count in skipped.items():
            print(f"  {reason}: {count}")
    if len(sft_rows) < 50:
        print("[WARN] 有效样本 < 50，LoRA 容易过拟合，建议先补到 200 条以上")
    intents = Counter(row["intent"] for row in sft_rows if row["intent"])
    if intents:
        print("意图分布：", dict(intents))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
