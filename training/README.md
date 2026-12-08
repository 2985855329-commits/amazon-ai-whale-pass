# training：意图分类（BERT）与生成（Qwen3 + LoRA）离线链路

服务默认走零依赖的词典代理头，本目录用于把你的标注数据变成真实权重，产物直接被
`backend` 加载。所有脚本都不在服务启动路径上，装不装依赖都不影响 `/api/v1/chat`。

```
training/
├── common/            # 标签单一事实来源、JSONL 工具、chat 模板与 label 遮蔽
├── intent/            # 数据校验 → BERT 多标签微调 → 评测 → ONNX 导出
│   ├── seed_examples.jsonl   # 标注模板（每类若干条，按此格式扩到 200~300/类）
│   └── data/                 # 你的 train.jsonl / dev.jsonl（已 gitignore）
├── lora/              # badcase → SFT 指令集 → Qwen3 LoRA → 基座对照评测 → 合并
│   ├── raw_badcases.example.jsonl
│   └── data/                 # sft.jsonl / eval.jsonl（已 gitignore）
└── artifacts/         # 训练产物（已 gitignore）
```

## 一、安装

```bash
python -m venv .venv-train && .venv-train/Scripts/activate   # Windows
pip install -r training/requirements-train.txt
```

服务运行环境保持 `requirements.txt` 不变即可。

## 二、意图分类（BERT 多标签）

### 1. 标注格式

一行一个 JSON，`labels` 支持多标签（一句 query 可同时命中 listing + compliance）：

```json
{"text": "把这段描述改到合规为止，直接给我可以上架的版本", "labels": ["compliance_check", "listing_optimization"], "source": "seed"}
```

规模建议：**每类 200~300 条，总计 1600~2400 条**；其中 10%~20% 做多标签样本，
否则真实场景的多意图请求会被压成单标签，路由退化成 single 分支。

### 2. 校验

```bash
python -m training.intent.validate_dataset training/intent/data/train.jsonl --min-per-label 150
```

检查项：未知标签、空文本、标签缺失、类别为空、严重不均衡（<min-per-label 告警）、
重复文本、超长文本。返回码非 0 表示有硬错误，先修再训。

### 3. 微调

```bash
python -m training.intent.train_bert \
  --train training/intent/data/train.jsonl \
  --dev training/intent/data/dev.jsonl \
  --model hfl/chinese-roberta-wwm-ext \
  --epochs 4 --lr 3e-5 --batch-size 16 --max-length 128 \
  --out training/artifacts/intent-bert
```

- 损失：`BCEWithLogitsLoss`（`problem_type="multi_label_classification"`），与线上 sigmoid 多标签一致
- 阈值：训练结束在 dev 上**逐类扫描 0.05~0.95**，写入 `thresholds.json`（默认 0.5 通常偏高）
- 产物：`config.json` / 权重 / tokenizer / `thresholds.json` / `metrics.json`

| 中文意图分类常用基座 | 参数量 | 8 类 micro-F1 经验值（2k 样本） |
|---|---|---|
| `bert-base-chinese` | 110M | 0.86~0.90 |
| `hfl/chinese-roberta-wwm-ext` | 110M | 0.88~0.92 |
| `hfl/chinese-macbert-base` | 110M | 0.88~0.92 |

### 4. 评测

```bash
python -m training.intent.evaluate_bert \
  --model training/artifacts/intent-bert \
  --data training/intent/data/dev.jsonl \
  --report evals/intent_report.json --baseline-proxy
```

输出逐类 P/R/F1、macro/micro F1、错分样本；`--baseline-proxy` 同时评测词典代理头，
报告里能直接看到「真实分类头 vs 词典头」的差距，这个对比就是面试时最有说服力的一页。

### 5. 上线

```bash
# 直接加载 PyTorch 权重
set INTENT_PROVIDER=bert
set INTENT_MODEL_PATH=training/artifacts/intent-bert

# 或先导出 ONNX（CPU 推理更快），再指向 onnx 目录
python -m training.intent.export_onnx --model training/artifacts/intent-bert
```

`GET /api/v1/health` 的 `providers.intent` 会显示 `bert`；若权重缺失或依赖未装，
自动回落为 `bert-fallback`（词典头），业务不中断。

## 三、生成侧（Qwen3 + LoRA）

### 1. badcase 转 SFT

```bash
python -m training.lora.build_sft_dataset \
  --input training/lora/raw_badcases.jsonl \
  --sft-out training/lora/data/sft.jsonl \
  --eval-out training/lora/data/eval.jsonl
```

- 自动跳过答案为空 / 「（待人工标注标准答案）」/ 短于 20 字的样本（这些属于未标注）
- 输出 `{"messages":[system,user,assistant]}`，训练时用 tokenizer 自带的 chat template 渲染
- 建议 **200 条以上**再开训，少于 50 条会过拟合

### 2. 训练

```bash
# 14B QLoRA（16~20G 显存）
python -m training.lora.train_lora \
  --model Qwen/Qwen3-14B --data training/lora/data/sft.jsonl \
  --out training/artifacts/qwen3-lora-ops \
  --epochs 2 --lr 1e-4 --batch-size 1 --grad-accum 8 --max-length 1024 \
  --lora-r 16 --lora-alpha 32 --4bit --bf16

# 8B / 4G 显卡：先降长度与 rank
#   --model Qwen/Qwen3-8B --max-length 768 --lora-r 8 --4bit
```

关键实现（对应简历里那两句话）：

| 简历表述 | 代码位置 | 说明 |
|---|---|---|
| chat template 训练推理一致 | `common/chat_format.py::_render` | 训练与推理都走 `apply_chat_template`，无 template 才退化 ChatML |
| prompt 段 label 遮蔽 | `common/chat_format.py::encode_supervised` | 前缀 token 置 `-100`，仅 assistant 段计 loss |
| 基座对照评测 | `lora/eval_compare.py` | 同批 prompt 跑基座与微调，规则打分 + 可选 LLM judge |

### 3. 评测与合并

```bash
python -m training.lora.eval_compare \
  --model Qwen/Qwen3-14B --adapter training/artifacts/qwen3-lora-ops \
  --prompts training/lora/data/eval.jsonl --report evals/lora_compare.json

python -m training.lora.merge_lora --model Qwen/Qwen3-14B \
  --adapter training/artifacts/qwen3-lora-ops --out training/artifacts/qwen3-ops-merged
```

打分维度：要点覆盖率、证据编号引用（KB-xxx）、可执行动作（编号步骤/数量/时间窗）、
禁词安全、长度合理性；报告给出基座均分、微调均分与胜率。

## 四、自检

```bash
python -m pytest tests/test_training_framework.py -q
```

覆盖：标签与 `IntentType` 枚举一致、label 遮蔽只作用于 assistant 段、数据校验能拦未知标签、
badcase 过滤逻辑、四个重脚本在无 GPU / 无 transformers 环境下 `--help` 可运行。

## 五、常见问题

| 现象 | 处理 |
|---|---|
| `torch` 装完 `import` 报 DLL 错误 | Windows 用 `pip install torch --index-url https://download.pytorch.org/whl/cu121` 指定 CUDA 版本 |
| 显存 OOM | 依次：`--4bit` → `--max-length 768` → `--lora-r 8` → `--batch-size 1 --grad-accum 16` |
| 训练 loss 下降但评测不涨 | 检查是否 prompt 段未遮蔽（`encode_supervised` 的 `supervised[0] > 0`）、学习率是否过大 |
| 8 类中某类 F1 明显偏低 | 该意图与相邻意图语义重叠（如 order_fulfillment / buyer_after_sales / inventory_replenishment），先补多标签样本再训 |
| 意图头吃满 CPU | 导出 ONNX 后把 `INTENT_MODEL_PATH` 指向 onnx 目录，并设 `INTENT_DEVICE=cpu` |
