"""意图分类真实适配器：加载 training 产出的 BERT / ONNX 权重。

端口 ``IIntentClassifier`` 不变，因此路由策略、API、前端全部零改动：
  INTENT_PROVIDER=bert + INTENT_MODEL_PATH=training/artifacts/intent-bert

任何环节不可用（未装 transformers / onnxruntime、权重缺失、推理异常）都回落到
词典代理分类头，并在 ``health`` 的 providers.intent 里标出 ``bert-fallback``，
与检索链路的 provider 降级保持同一套语义。
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

from ..domain.intent import IIntentClassifier, INTENT_META, IntentPrediction, IntentScore, IntentType
from ..domain.shared import Confidence
from .intent_classifier import FineTunedBertIntentClassifier


class BertIntentClassifier(IIntentClassifier):
    """多标签 sigmoid 分类：prob = sigmoid(logits + 纠偏加成)。"""

    def __init__(self, model_path: str, thresholds_path: str = "", device: str = "cpu",
                 max_length: int = 128) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.max_length = max_length
        self.provider = "bert"
        self._fallback = FineTunedBertIntentClassifier()
        self._lock = threading.Lock()
        self._loaded = False
        self._backend = ""  # onnx | torch
        self._session = None
        self._tokenizer = None
        self._model = None
        self._labels: list[str] = []
        self._thresholds: dict[str, float] = {}
        self._corrections: dict[str, tuple[IntentType, float]] = {}
        self._load_meta(thresholds_path)

    # --- 初始化 ---
    def _load_meta(self, thresholds_path: str) -> None:
        from ..domain.intent import IntentType as _I  # noqa: F401  保持枚举导入一致性
        meta_path = Path(thresholds_path) if thresholds_path else self.model_path / "thresholds.json"
        if meta_path.exists():
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            self._labels = list(payload.get("labels", []))
            default = float(payload.get("default", 0.5))
            self._thresholds = {
                label: float(payload.get("per_label", {}).get(label, {}).get("threshold", default))
                for label in self._labels
            }
        if not self._labels:
            self._labels = [intent.value for intent in IntentType]
            self._thresholds = {label: 0.5 for label in self._labels}

    @property
    def model_version(self) -> str:
        suffix = "onnx" if self._backend == "onnx" else "torch"
        return f"bert-intent-{suffix}@{self.model_path.name}"

    # --- 推理后端装载 ---
    def _try_load_onnx(self) -> bool:
        onnx_file = self.model_path / "model.onnx"
        if not onnx_file.exists():
            return False
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError:
            return False
        providers = ["CUDAExecutionProvider"] if self.device != "cpu" else ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(onnx_file), providers=providers)
        tokenizer_file = self.model_path / "tokenizer.json"
        if not tokenizer_file.exists():
            return False
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding()
        self._tokenizer = tokenizer
        self._numpy = np
        self._backend = "onnx"
        return True

    def _try_load_torch(self) -> bool:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            return False
        if not (self.model_path / "config.json").exists():
            return False
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path, trust_remote_code=True,
        ).to(self.device).eval()
        self._backend = "torch"
        return True

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        with self._lock:
            if self._loaded:
                return True
            if self._try_load_onnx() or self._try_load_torch():
                self._loaded = True
                return True
            # 任一依赖缺失：永久降级，避免每次请求重试
            self.provider = "bert-fallback"
            return False

    # --- 推理 ---
    def _logits(self, text: str) -> list[float]:
        if self._backend == "onnx":
            encoded = self._tokenizer.encode(text)
            ids = self._numpy.array([encoded.ids], dtype=self._numpy.int64)
            mask = self._numpy.array([encoded.attention_mask], dtype=self._numpy.int64)
            outputs = self._session.run(None, {"input_ids": ids, "attention_mask": mask})
            return [float(value) for value in outputs[0][0]]
        inputs = self._tokenizer(text, truncation=True, max_length=self.max_length, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self._torch.no_grad():
            logits = self._model(**inputs).logits[0]
        return [float(value) for value in logits]

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exp = math.exp(value)
        return exp / (1.0 + exp)

    def classify(self, query: str, context: str = "") -> IntentPrediction:
        started = time.perf_counter()
        if not self._ensure_loaded():
            return self._fallback.classify(query, context)

        augmented = f"{query} {context}".strip() if context else query
        started = time.perf_counter()
        try:
            logits = self._logits(augmented)
        except Exception:  # noqa: BLE001 - 推理异常同样降级，不阻断业务
            self.provider = "bert-fallback"
            return self._fallback.classify(query, context)

        lowered = query.lower()
        scores: list[IntentScore] = []
        for index, intent in enumerate(self._intent_types()):
            if index >= len(logits):
                break
            logit = logits[index]
            for term, (target, weight) in self._corrections.items():
                if target == intent and term in lowered:
                    logit += 0.85 * weight
            scores.append(IntentScore(intent, Confidence(min(1.0, max(0.0, self._sigmoid(logit))))))
        scores.sort(key=lambda item: (-item.value, item.intent.value))
        return IntentPrediction(
            query=query, scores=scores, model_version=self.model_version,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _intent_types(self) -> list[IntentType]:
        mapping = {intent.value: intent for intent in IntentType}
        ordered = [mapping[label] for label in self._labels if label in mapping]
        return ordered or list(IntentType)

    def add_correction(self, text: str, intent: IntentType, weight: float = 1.0) -> None:
        import re
        for fragment in list(dict.fromkeys(re.findall(r"[\u4e00-\u9fff]{2,4}", text)))[:4]:
            self._corrections[fragment] = (intent, weight)

    def intent_labels(self) -> list[dict]:
        return [
            {"intent": intent.value, "label": meta.label, "short": meta.short,
             "collection": meta.collection, "color": meta.color,
             "description": meta.description, "slo_ms": meta.slo_ms,
             "agents": list(meta.agents)}
            for intent, meta in INTENT_META.items()
        ]


def bert_ready(model_path: str) -> bool:
    """轻量探测：权重目录存在且至少一种推理后端可用。"""
    path = Path(model_path)
    if not path.exists():
        return False
    has_onnx = (path / "model.onnx").exists()
    has_torch = (path / "config.json").exists()
    if not (has_onnx or has_torch):
        return False
    if has_onnx:
        try:
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            pass
    try:
        import transformers  # noqa: F401
        return has_torch
    except ImportError:
        return False


def describe(model_path: str) -> dict:
    path = Path(model_path)
    return {
        "path": str(path),
        "exists": path.exists(),
        "onnx": (path / "model.onnx").exists(),
        "torch": (path / "config.json").exists(),
        "device": os.getenv("INTENT_DEVICE", "cpu"),
    }
