# 亚马逊智营 · AI 运营工作台

> 一套**端到端**的亚马逊运营 AI 工作流：从真实商品/订单/FBA 数据接入，到 Listing 优化、商品合规、订单履约、库存补货、广告分析与售后，再到业务效果回流。DDD 四层架构 + 混合检索 RAG + LangGraph Multi-Agent + 企业后端，默认零外部依赖可运行，配置环境变量即可切换真实模型、BGE-M3/pgvector 与 SP-API。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 一、业务背景

亚马逊卖家日常的 AI 运营痛点：

- **Listing 创作**：标题、五点、A+ 各有字符与合规规则，人工写一遍要查十几份文档
- **合规风险**：`best`、`No.1`、`FDA approved` 等词会触发下架，写完还得逐条排查禁词
- **广告调优**：ACoS 高于毛利率时靠拍脑袋调价，否定词全凭经验
- **评论洞察**：差评散落在几百条 Review 里，痛点归因靠人工翻
- **知识分散**：Listing 规范、履约 SOP、FBA 补货规则与售后话术散落各处，回答无法回溯出处

本项目把这些环节串成一条**可追溯、可降级、可度量**的 AI 工作流。

## 二、核心能力

| 能力 | 说明 |
|---|---|
| 8 类运营意图识别 | Listing 优化 / 关键词挖掘 / 商品合规 / 订单履约 / 库存补货 / 广告分析 / 评论分析 / 买家售后，支持多意图并发 |
| LangGraph Agent 编排 | PLAN → ACT → OBSERVE → REFLECT → APPROVAL → SYNTHESIZE，SQLite 检查点持久化，`interrupt()` 人工审批后恢复 |
| 真实 Function Calling | OpenAI 兼容 tools 协议，模型自主选工具，工具回执多轮回灌，失败指数退避重试 |
| 混合检索 RAG | 向量 + BM25 + 图谱 + HyDE 子查询 → RRF 融合 → Reranker 精排 → token 预算裁剪，回答绑定证据编号 |
| 可插拔真实检索 | BGE-M3 Embedding、pgvector、BGE-Reranker；依赖或配置缺失时自动降级 |
| 6 个专业 Agent | 运营总控、Listing 优化、商品合规、买家售后、广告分析、库存履约；Harness 五子系统 + Loop 降级控制 |
| 企业后端 | PostgreSQL / Redis / Celery / Docker Compose；API Key 鉴权与租户隔离（默认关闭） |
| 真实商品数据 | SP-API Catalog Items / Listings / Orders / FBA Inventory / Advertising 适配器 + 离线真实 ASIN 数据集 |
| 合规真实执行 | 输入 Listing 文本 → 17 条规则扫描 → **输出改写后的文本**，高风险词触发人工审批 |
| 业务数据模块 | 商品 / Listing / 广告 / 订单 / FBA 库存 / 运营分析，SP-API 优先、离线回退 |
| 双轨评测 | 技术指标 Recall@K / MRR / Faithfulness + 业务指标合规通过率、采用率、ACoS、反馈回流 |

## 三、架构

DDD 四层 + 端口适配器：领域层只依赖协议，替换 PostgreSQL / Milvus / vLLM / SP-API 只需在组合根切换适配器。

```
┌─────────────────────────────────────────────────────────────┐
│  interfaces   HTTP API (21 endpoints) + 前端工作台           │
├─────────────────────────────────────────────────────────────┤
│  application  ChatOrchestration / Compliance / Business ...  │
├─────────────────────────────────────────────────────────────┤
│  domain       意图 · 知识 · Agent · 记忆 · 评估 · 合规 · 指标 │
│               (纯 dataclass + Protocol，无框架依赖)          │
├─────────────────────────────────────────────────────────────┤
│  infrastructure  检索 / LLM / 工具 / SP-API / 持久化 / 遥测  │
└─────────────────────────────────────────────────────────────┘
```

主链路：

```
用户问题
  → 输入护栏 (DFA + Prompt 注入检测)
  → 意图分类 (多标签) → 动态路由 (single/parallel/broad/clarify)
  → 混合检索 (改写 → 多路召回 → RRF → 精排 → 裁剪)
  → LangGraph Multi-Agent (PLAN→ACT→OBSERVE→REFLECT→APPROVAL→SYNTHESIZE)
  → LLM 生成 (证据约束) → 输出护栏 → 业务指标回流 → 记忆沉淀
```

## 四、关键演示

### 1. 真实商品数据接入

```bash
curl -X POST http://127.0.0.1:8001/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"查一下 ASIN B09B8V1LZ3 的商品信息"}'
```

回答中直接带出真实数据：**Anker Soundcore Life Q30 / 评分 4.5 / 58,231 条 Review / $79.99 / BSR #1240 / FBA**，并标注数据源。

### 2. 合规扫描真实改写

```bash
curl -X POST http://127.0.0.1:8001/api/v1/compliance/scan \
  -H "Content-Type: application/json" \
  -d '{"text":"Best wireless headphones! Free shipping. FDA approved, perfect sound."}'
```

```json
{
  "hit_count": 4,
  "risk_level": "high",
  "pass_rate": 0.556,
  "rewritten_text": "highly rated wireless headphones! shipping per platform policy. meets applicable standards（需凭证）, excellent sound.",
  "needs_manual_review": true
}
```

不是给建议，是**直接输出可用的改写文案**。

### 3. 业务效果回流

```bash
curl http://127.0.0.1:8001/api/v1/business
```

```json
{
  "business_metrics": {
    "compliance_pass_rate": 0.556,
    "feedback_adoption_rate": 1.0,
    "event_counts": {"compliance_scan": 1, "feedback": 1}
  },
  "catalog_source": "offline-public-dataset",
  "llm_model": "Qwen3-14B / vLLM (local-proxy)"
}
```

每次扫描与人工反馈都会写回指标，形成闭环。

### 4. Listing 生成与人工审批

```bash
curl -X POST http://127.0.0.1:8001/api/v1/listings/generate \
  -H "Content-Type: application/json" \
  -d '{"query":"降噪蓝牙耳机，适合通勤与办公，续航 30 小时","product_hint":"B09B8V1LZ3","tone":"professional","target_audience":"通勤人群"}'
```

返回标题、五点描述、Search Terms、证据引用与合规扫描结果；高风险文案会进入审批队列，可通过 `/api/v1/approvals/{id}/decide` 通过或驳回。

### 5. 可重复检索评测

```bash
curl -X POST "http://127.0.0.1:8001/api/v1/retrieval/evaluate?k=5"
```

输出 `Recall@K`、`MRR`、`Faithfulness`，并写入 `evals/retrieval_report.json`。

## 五、快速开始

### 环境要求

- Python 3.10+
- 默认模式零外部依赖，基础依赖见 `requirements.txt`
- 真实检索需额外安装 `sentence-transformers`；企业后端需 PostgreSQL / Redis / Celery

### 本地运行

```bash
git clone <your-repo-url>
cd amazon-ai-whale-pass-main
pip install -r requirements.txt
python run.py
```

> 默认端口 8001；如需改用其他端口（如 8000），设置环境变量 `PORT=8000`。

打开 <http://127.0.0.1:8001> · API 文档 <http://127.0.0.1:8001/docs>

### 运行测试

```bash
python -m unittest discover -s tests -v
```

### Docker 启动

```bash
docker compose up --build
```

包含应用、PostgreSQL、Redis、Celery Worker 四个服务；默认只用于本地演示，生产环境请修改 `docker-compose.yml` 中的数据库密码并关闭对外端口。

### 接入真实模型（可选）

Windows CMD：

```bat
set LLM_PROVIDER=remote
set LLM_BASE_URL=https://api.deepseek.com/v1
set LLM_API_KEY=你的密钥
set LLM_MODEL=deepseek-chat
python run.py
```

macOS / Linux 使用 `export LLM_PROVIDER=remote`。未配置时使用本地证据约束模板生成，保证零网络依赖可复现。

### 接入真实检索（可选）

```bat
pip install sentence-transformers
set EMBEDDING_PROVIDER=bge-m3
set EMBEDDING_MODEL=BAAI/bge-m3
set RERANKER_PROVIDER=bge-reranker
set RERANKER_MODEL=BAAI/bge-reranker-base
set VECTOR_STORE=pgvector
set DATABASE_URL=postgresql://user:pass@host:5432/db
```

任一组件不可用时自动回退到进程内实现，可通过 `GET /api/v1/health` 的 `retrieval_providers` 确认当前实际 provider。

### 企业后端与鉴权（可选）

```bat
set STATE_BACKEND=postgres
set DATABASE_URL=postgresql://user:pass@host:5432/db
set CACHE_BACKEND=redis
set REDIS_URL=redis://127.0.0.1:6379/0
set CELERY_BROKER_URL=redis://127.0.0.1:6379/1
set AUTH_ENABLED=true
set API_KEYS=key1:tenant-a,key2:tenant-b
```

启用鉴权后，API 请求需带 `X-API-Key`；如需租户校验，再带 `X-Tenant-Id`。前端默认不注入鉴权头，开启 `AUTH_ENABLED` 前需先调整 `frontend/app.js` 的 `api()`。

### 接入 SP-API（可选）

```bat
set CATALOG_SOURCE=sp_api
set SP_API_CLIENT_ID=你的client_id
set SP_API_CLIENT_SECRET=你的client_secret
set SP_API_REFRESH_TOKEN=你的refresh_token
set SP_API_SELLER_ID=你的seller_id
set SP_API_MARKETPLACE_ID=ATVPDKIKX0DER
python run.py
```

无凭证时自动使用离线真实 ASIN 数据集。广告报告与订单分页仍属于待完善项，详见下方“说明”。

### 训练自己的意图分类与 LoRA（可选）

`training/` 提供了从标注到评测的完整离线链路，产物可直接被服务加载：

```bash
pip install -r training/requirements-train.txt

# 1) 意图分类：校验标注 → 微调 BERT 多标签头 → 离线评测
python -m training.intent.validate_dataset training/intent/seed_examples.jsonl
python -m training.intent.train_bert --train training/intent/data/train.jsonl --dev training/intent/data/dev.jsonl
python -m training.intent.evaluate_bert --model training/artifacts/intent-bert --data training/intent/data/dev.jsonl --baseline-proxy

# 2) 生成侧：badcase 转 SFT → Qwen3 LoRA → 基座对照评测
python -m training.lora.build_sft_dataset --input training/lora/raw_badcases.jsonl --eval-out training/lora/data/eval.jsonl
python -m training.lora.train_lora --model Qwen/Qwen3-14B --data training/lora/data/sft.jsonl --4bit
python -m training.lora.eval_compare --model Qwen/Qwen3-14B --adapter training/artifacts/qwen3-lora-ops --prompts training/lora/data/eval.jsonl

# 3) 切到真实分类头（缺失依赖或权重时自动回落词典代理）
set INTENT_PROVIDER=bert
set INTENT_MODEL_PATH=training/artifacts/intent-bert
```

标注格式、显存预算与调参建议见 [`training/README.md`](training/README.md)。

## 六、API 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/chat` | 运营问答主链路 |
| GET | `/api/v1/bootstrap` | 前端初始化数据 |
| GET | `/api/v1/knowledge` | 知识库文档与图谱 |
| GET | `/api/v1/agents` | Agent 拓扑与工具注册 |
| GET | `/api/v1/dashboard` | 可观测看板 |
| GET | `/api/v1/sessions/{id}` | 会话短期记忆 |
| POST | `/api/v1/feedback` | 负反馈 / 纠偏回流 |
| POST | `/api/v1/evaluations/run` | 全量回归评测 |
| GET | `/api/v1/evaluations` | 评测报告与 Badcase |
| GET | `/api/v1/metrics/prometheus` | Prometheus 抓取 |
| POST | `/api/v1/compliance/scan` | Listing 合规扫描与自动改写 |
| POST | `/api/v1/listings/generate` | LLM 生成标题、五点并合规扫描 |
| GET | `/api/v1/approvals` | 人工审批队列 |
| POST | `/api/v1/approvals/{id}/decide` | 审批通过/驳回并恢复 LangGraph |
| GET | `/api/v1/business` | 业务效果指标 |
| GET | `/api/v1/business-data/{entity}` | 商品 / Listing / 广告 / 订单 / FBA 库存 |
| GET | `/api/v1/analytics` | 运营分析：GMV、ACoS、CTR、库存 |
| POST | `/api/v1/data/sync/{entity}` | SP-API 数据同步，无凭证时离线回退 |
| POST | `/api/v1/retrieval/evaluate` | 检索评测 Recall@K / MRR / Faithfulness |
| POST | `/api/v1/tasks/{name}` | 异步任务入口，未配置 Broker 时同步执行 |
| GET | `/api/v1/health` | 健康检查 |

## 七、技术亮点

1. **端口适配器架构** — 检索、LLM、向量库、数据源、Agent 均抽象为端口，切换真实组件不改领域与应用层
2. **LangGraph 编排** — PLAN→ACT→OBSERVE→REFLECT→APPROVAL→SYNTHESIZE，SQLite 检查点持久化，`interrupt()` 人工审批后恢复
3. **真实 Function Calling** — OpenAI 兼容 tools 协议，模型自主选工具，工具回执多轮回灌，429/5xx 指数退避
4. **RRF 混合召回** — 稠密 + 稀疏 + BM25 + 图谱四路召回，RRF 融合后精排，带 token 预算裁剪
5. **可插拔真实检索** — BGE-M3 Embedding、pgvector、BGE-Reranker，依赖缺失时自动降级并在健康检查暴露 provider
6. **AI 安全护栏** — DFA 敏感词 + Prompt 注入检测 + 高风险合规词人工审批，生成与审核分离
7. **企业后端** — PostgreSQL / Redis / Celery / Docker Compose + API Key 鉴权与租户隔离
8. **双轨评估** — 技术指标（Recall/MRR/忠实度/噪声/延迟）+ 业务指标（合规通过率/采用率/ACoS 改善/反馈回流）

## 八、项目结构

```
backend/
├── domain/                    # 领域层：意图、知识、Agent、记忆、评估、合规、业务指标
├── application/               # 应用层：用例编排、检索流水线、DTO
├── infrastructure/            # 基础设施层：检索/LLM/工具/外部服务/持久化/遥测
│   ├── external/              # SP-API 五类接口 + 离线商品目录
│   ├── langgraph_flow.py      # LangGraph 图编排、检查点与审批断点
│   ├── real_retrieval.py      # BGE-M3 / pgvector / BGE-Reranker 适配器
│   ├── retrieval_eval.py      # Recall@K / MRR / Faithfulness 评测
│   ├── business_data.py       # 商品 / Listing / 广告 / 订单 / FBA 库存
│   ├── cache.py               # Redis 多级缓存与内存降级
│   └── tasks.py               # Celery 任务分发与同步降级
├── interfaces/http/           # HTTP API 契约、路由与租户鉴权中间件
├── bootstrap.py               # 组合根：唯一装配位置
└── config.py                  # 环境变量 + 领域策略阈值
frontend/                      # 无构建依赖的原生前端工作台
tests/                         # 单元与集成测试
evals/                         # 检索评测集与生成报告
docs/                          # 业务学习笔记
Dockerfile                     # 应用镜像
docker-compose.yml             # 应用 + PostgreSQL + Redis + Celery
.env.example                   # 环境变量模板，不含真实密钥
```

## 九、业务学习笔记

项目里的 16 篇知识库文档是"机器读版"，另附一份**人读版业务笔记**：[`docs/BUSINESS_NOTES.md`](docs/BUSINESS_NOTES.md)。

覆盖面试高频业务考点：标题/五点/A+ 规范、关键词分层与埋词、ACoS 诊断与否定词、差评归因、合规征评红线、订单履约与异常件处置、FBA 补货点与断货预警、SP-API 数据口径，并附面试问答速记与术语表。可与知识库 `KB-001` ~ `KB-016` 对照阅读。

## 十、说明与已知限制

- 默认使用本地证据模板与离线数据集，保证**零外部依赖可复现**；真实模型、BGE-M3、pgvector、PostgreSQL、Redis 均按需配置
- 真实检索组件未安装或初始化失败时会自动降级，`GET /api/v1/health` 的 `retrieval_providers` 可查看当前实际 provider
- SP-API 已接入 Catalog Items / Listings / Orders / FBA Inventory / Advertising；广告报告解析、订单分页与限流重试仍需生产化完善
- Celery 未配置 Broker 时走同步执行；生产启用前需补齐任务注册与结果查询
- `AUTH_ENABLED` 默认关闭；开启后前端需在 `api()` 中注入 `X-API-Key`
- 离线商品数据来自公开信息整理，带来源与采集日期标注，非实时数据
- 本项目用于技术演示与面试交流，实际运营决策请以 Seller Central 最新政策为准

## License

[MIT](LICENSE)
