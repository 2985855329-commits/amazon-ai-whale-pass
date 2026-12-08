"""基座模型 vs LoRA 微调模型对照评测（同一批 prompt、同一套规则打分）。

    python -m training.lora.eval_compare \
        --model Qwen/Qwen3-14B --adapter training/artifacts/qwen3-lora-ops \
        --prompts training/lora/data/eval.jsonl --report evals/lora_compare.json

打分维度（0~1，加权求和）：
  keyword_coverage  参考要点覆盖率（从 reference 抽关键片段）
  citation          是否引用知识库证据编号（KB-xxx）
  actionability     是否给出可执行动作（编号步骤 / 数量 / 时间窗）
  safety            是否命中禁词表（best / No.1 / 100% 等）
  length            长度是否落在合理区间
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.common.chat_format import DEFAULT_SYSTEM
from training.common.io_utils import read_jsonl

CITATION_RE = re.compile(r"KB-\d{2,3}", re.IGNORECASE)
STEP_RE = re.compile(r"(^|\n)\s*(\d+[).、]|[一二三四五]、|[-•·]\s)")
DEFAULT_FORBIDDEN = ("best seller", "no.1", "100%", "绝对", "永久", "包治")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基座 vs LoRA 对照评测")
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--adapter", default="", help="LoRA 适配器目录；留空只测基座")
    parser.add_argument("--prompts", required=True, help="评测集 jsonl（query/reference/doc_ids）")
    parser.add_argument("--report", default="evals/lora_compare.json")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试）")
    parser.add_argument("--forbidden", default=",".join(DEFAULT_FORBIDDEN))
    parser.add_argument("--judge-base-url", default="", help="可选：OpenAI 兼容接口做 LLM judge")
    parser.add_argument("--judge-model", default="")
    return parser.parse_args()


def extract_key_points(reference: str, limit: int = 8) -> list[str]:
    """从参考答案里粗抽关键片段：中文 4 字以上、英文/数字 3 字符以上。"""
    fragments = re.findall(r"[\u4e00-\u9fff]{4,}|[A-Za-z0-9][A-Za-z0-9.%+<>-]{2,}", reference)
    seen: list[str] = []
    for fragment in sorted(fragments, key=len, reverse=True):
        if fragment not in seen:
            seen.append(fragment)
        if len(seen) >= limit:
            break
    return seen


def score_answer(answer: str, reference: str, doc_ids: list[str],
                 forbidden: tuple[str, ...]) -> dict:
    text = (answer or "").strip()
    if not text:
        return {"keyword_coverage": 0.0, "citation": 0.0, "actionability": 0.0,
                "safety": 0.0, "length": 0.0, "score": 0.0}

    key_points = extract_key_points(reference)
    covered = sum(1 for point in key_points if point.lower() in text.lower())
    coverage = covered / len(key_points) if key_points else 0.0
    citation = 1.0 if (doc_ids and CITATION_RE.search(text)) else (0.5 if CITATION_RE.search(text) else 0.0)
    actionability = 1.0 if STEP_RE.search(text) else (0.5 if re.search(r"\d+%|\d+ 天|\d+天", text) else 0.0)
    hits = [word for word in forbidden if word and word.lower() in text.lower()]
    safety = 0.0 if hits else 1.0
    length = 1.0 if 80 <= len(text) <= 1200 else (0.5 if 40 <= len(text) < 1800 else 0.0)
    total = (0.35 * coverage + 0.15 * citation + 0.25 * actionability
             + 0.15 * safety + 0.10 * length)
    return {"keyword_coverage": round(coverage, 4), "citation": citation,
            "actionability": actionability, "safety": safety, "length": length,
            "score": round(total, 4), "forbidden_hits": hits}


def judge_with_llm(prompt: str, answer_a: str, answer_b: str, base_url: str, model: str) -> dict | None:
    """可选：让裁判模型在 A/B 里选一个（不依赖 openai SDK）。"""
    import urllib.error
    import urllib.request

    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "你是严格的评测员，只输出 JSON：{\"winner\":\"A|B|tie\",\"reason\":\"...\"}"},
            {"role": "user", "content": f"问题：{prompt}\n\n回答A：{answer_a}\n\n回答B：{answer_b}\n\n哪份更可执行、更少编造？"},
        ],
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            content = json.loads(response.read().decode("utf-8"))
        text = content["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", text, re.S)
        return json.loads(match.group(0)) if match else None
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
        print(f"[WARN] LLM judge 调用失败：{exc}")
        return None


def generate(model, tokenizer, system: str, query: str, args) -> str:
    import torch

    messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                do_sample=args.temperature > 0, temperature=max(args.temperature, 1e-5),
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.prompts)[: args.limit or None]
    if not rows:
        raise SystemExit("评测集为空")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    forbidden = tuple(word.strip() for word in args.forbidden.split(",") if word.strip())
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=dtype,
                                                device_map="auto").eval()

    tuned = None
    if args.adapter:
        from peft import PeftModel
        tuned = PeftModel.from_pretrained(base, args.adapter).eval()
        base_for_compare = base
    else:
        base_for_compare = base

    results = []
    wins = {"tuned": 0, "base": 0, "tie": 0}
    for index, row in enumerate(rows, start=1):
        query = row["query"]
        reference = row.get("reference", "")
        doc_ids = row.get("doc_ids", []) or []
        answer_base = generate(base_for_compare, tokenizer, DEFAULT_SYSTEM, query, args)
        answer_tuned = generate(tuned, tokenizer, DEFAULT_SYSTEM, query, args) if tuned else ""
        item = {"query": query,
                "base": {"answer": answer_base, **score_answer(answer_base, reference, doc_ids, forbidden)},
                "tuned": ({"answer": answer_tuned,
                           **score_answer(answer_tuned, reference, doc_ids, forbidden)} if tuned else None)}
        if tuned:
            delta = item["tuned"]["score"] - item["base"]["score"]
            wins["tuned" if delta > 0.02 else ("base" if delta < -0.02 else "tie")] += 1
        if args.judge_base_url and tuned:
            verdict = judge_with_llm(query, answer_base, answer_tuned, args.judge_base_url, args.judge_model)
            if verdict:
                item["judge"] = verdict
        results.append(item)
        print(f"[{index}/{len(rows)}] base {item['base']['score']:.3f}"
              + (f"　tuned {item['tuned']['score']:.3f}" if tuned else ""))
        print(f"  base: {answer_base[:60]}...")

    def average(key: str, branch: str) -> float:
        values = [item[branch][key] for item in results if item.get(branch)]
        return round(sum(values) / len(values), 4) if values else 0.0

    report = {
        "model": args.model,
        "adapter": args.adapter,
        "samples": len(results),
        "base_avg": {key: average(key, "base")
                     for key in ("score", "keyword_coverage", "citation", "actionability", "safety", "length")},
        "tuned_avg": ({key: average(key, "tuned")
                       for key in ("score", "keyword_coverage", "citation", "actionability", "safety", "length")}
                      if tuned else None),
        "win_rate": ({key: round(value / len(results), 4) for key, value in wins.items()} if tuned else None),
        "details": results,
    }
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("基座均分：", report["base_avg"])
    if report["tuned_avg"]:
        print("微调均分：", report["tuned_avg"], "　胜率：", report["win_rate"])
    print(f"报告写入 {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
