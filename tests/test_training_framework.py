"""训练框架自检：标签一致性、label 遮蔽、数据校验与 badcase 过滤。

不依赖 torch / transformers，可在零外部依赖环境跑通。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.common.chat_format import IGNORE_INDEX, build_messages, encode_supervised
from training.common.labels import INTENT_LABELS, labels_to_vector
from training.common.io_utils import label_distribution, normalize_labels


class FakeTokenizer:
    """最小 tokenizer 替身：字符级编码，避免下载模型。"""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(char) % 997 for char in text]}


def test_intent_labels_match_domain_enum() -> None:
    from backend.domain.intent import IntentType

    assert list(INTENT_LABELS) == [intent.value for intent in IntentType]


def test_labels_vector_roundtrip() -> None:
    vector = labels_to_vector(["compliance_check", "listing_optimization"])
    assert len(vector) == len(INTENT_LABELS)
    assert vector.count(1.0) == 2
    assert vector[INTENT_LABELS.index("compliance_check")] == 1.0


def test_encode_supervised_masks_prompt_only() -> None:
    messages = build_messages("这段文案有没有禁词", "先查 best / No.1，再给出改写版本。", "compliance_check")
    encoded = encode_supervised(FakeTokenizer(), messages, max_length=256)
    labels = encoded["labels"]
    assert len(labels) == len(encoded["input_ids"])
    supervised = [index for index, value in enumerate(labels) if value != IGNORE_INDEX]
    assert supervised, "assistant 段必须参与 loss"
    assert supervised[0] > 0, "prompt 段必须被遮蔽"
    # 监督段与输入完全一致（非 -100 的位置保留原始 token）
    for index in supervised:
        assert labels[index] == encoded["input_ids"][index]


def test_normalize_labels_handles_both_shapes() -> None:
    assert normalize_labels({"label": "order_fulfillment"}) == ["order_fulfillment"]
    assert normalize_labels({"labels": ["order_fulfillment", "compliance_check", "order_fulfillment"]}) == [
        "order_fulfillment", "compliance_check"
    ]
    assert normalize_labels({}) == []


def test_label_distribution_covers_all_labels() -> None:
    rows = [{"text": "a", "labels": ["ad_optimization"]}, {"text": "b", "labels": ["order_fulfillment"]}]
    distribution = label_distribution(rows)
    assert set(distribution) == set(INTENT_LABELS)
    assert distribution["ad_optimization"] == 1
    assert distribution["listing_optimization"] == 0


def test_validate_dataset_flags_unknown_label(tmp_path: Path) -> None:
    data = tmp_path / "bad.jsonl"
    data.write_text(json.dumps({"text": "帮我写标题", "labels": ["not_an_intent"]},
                               ensure_ascii=False) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "training.intent.validate_dataset", str(data), "--min-per-label", "1"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="ignore",
    )
    assert result.returncode == 1
    assert "未知标签" in (result.stdout + result.stderr)


def test_validate_seed_dataset_passes() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "training.intent.validate_dataset",
         str(ROOT / "training/intent/seed_examples.jsonl"), "--min-per-label", "1"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="ignore",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_build_sft_dataset_filters_unlabeled(tmp_path: Path) -> None:
    source = tmp_path / "badcases.jsonl"
    rows = [
        {"case_id": "1", "query": "ACoS 太高怎么办", "intent": "ad_optimization",
         "expected_answer": "先拉 14 天搜索词报告，把 0 转化高花费词加否定精准，再把高 ACOS 投放组竞价下调 15%。",
         "doc_ids": ["KB-011"]},
        {"case_id": "2", "query": "怎么写标题", "intent": "listing_optimization",
         "expected_answer": "（待人工标注标准答案）", "doc_ids": []},
        {"case_id": "3", "query": "", "intent": "order_fulfillment", "expected_answer": "缺 query 应被跳过"},
    ]
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    sft_out = tmp_path / "sft.jsonl"
    eval_out = tmp_path / "eval.jsonl"
    result = subprocess.run(
        [sys.executable, "-m", "training.lora.build_sft_dataset", "--input", str(source),
         "--sft-out", str(sft_out), "--eval-out", str(eval_out)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="ignore",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = sft_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert [m["role"] for m in payload["messages"]] == ["system", "user", "assistant"]
    eval_row = json.loads(eval_out.read_text(encoding="utf-8").strip())
    assert eval_row["doc_ids"] == ["KB-011"]
    assert eval_row["query"] == "ACoS 太高怎么办"


@pytest.mark.parametrize("module", ["training.intent.train_bert", "training.lora.train_lora",
                                    "training.intent.evaluate_bert", "training.lora.eval_compare"])
def test_scripts_import_without_heavy_deps(module: str) -> None:
    result = subprocess.run([sys.executable, "-m", module, "--help"],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    assert result.returncode == 0, result.stderr
