# 掌柜智库 · 商品说明书 RAG 智能问答系统
[![zread](https://img.shields.io/badge/Ask_Zread-_.svg?style=for-the-badge&color=00b0aa&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/Ls123-bit/shopkeeper_brainer_EvaluationVersion)

一个生产级 RAG（检索增强生成）项目：以商品说明书为知识库，用户提问商品使用问题，系统经过多路混合检索与重排后生成带图片溯源的答案。内置一套完整的 **Ragas 分层评测体系**（检索层程序指标 + 生成层 LLM-as-judge）。

> 本仓库为评测版（Evaluation Version），仅包含业务代码与评测体系；配置全部走环境变量，不包含任何密钥与内部地址。

## 核心特性

- **双 LangGraph 管线**：文档导入（多格式解析 → OCR → 图片 VLM 描述 → 切分 → 嵌入 → 入库）与问答（意图确认 → 多路检索 → RRF 融合 → 重排 → 流式生成 → 图片白名单校验）
- **混合检索**：BGE-M3 稠密 + 稀疏（B-M25 风格 token 权重）双路召回，叠加 HyDE 查询扩展，RRF 融合后接 Reranker 精排
- **图片溯源防幻觉**：答案中的图片 URL 经白名单后置校验，杜绝伪造链接；SSE 流式输出中缓冲 `【图片】` 标记防闪现
- **Ragas 分层评测**：检索层零 LLM 成本指标（gold 命中率 / Recall@5 / MRR）+ 生成层四件套（Faithfulness / Answer Relevancy / Context Precision / Context Recall），裁判 LLM 双轨可插拔（云端 qwen-flash / 本地 Ollama），judge 结果磁盘缓存，支持增量评测与回归门禁

## 架构

```mermaid
flowchart LR
    subgraph Import[导入管线 import_processor]
        A[entry_node] --> B[parse_to_md<br/>docx/pdf/pptx/xlsx/html/image/txt]
        B --> C[md_to_img<br/>VLM 图片描述]
        C --> D[item_name_recognition<br/>商品名识别]
        D --> E[document_split]
        E --> F[embedding_chunks<br/>BGE-M3 稠密+稀疏]
        F --> G[import_milvus<br/>Milvus + MinIO + Mongo]
    end
    subgraph Query[问答管线 query_processor]
        H[item_name_confirmed] --> I[HyDE / Hybrid 检索]
        I --> J[RRF 融合]
        J --> K[Reranker 精排]
        K --> L[答案生成<br/>SSE 流式]
        L --> M[answer_output<br/>图片白名单校验]
    end
    G --> H
```

## 目录结构

```
knowledge/                  # 主工程
├── api/                    # FastAPI 路由（导入 / 问答，SSE）
├── core/                   # 依赖注入与路径常量
├── front/                  # 前端页面（import.html / chat.html）
├── processor/
│   ├── import_processor/   # 导入管线（含多格式解析器 parsers/ 与 OCR）
│   └── query_processor/    # 问答管线
├── test/                   # 各组件手动验证脚本
├── tools/                  # 数据回填等工具脚本
└── utils/                  # 客户端封装（LLM/MinIO/Milvus/Mongo）与工具函数
evals/                      # Ragas 分层评测体系（详见 evals/README.md）
tests/                      # pytest 单测（评测指标 / 管线 / 解析器）
```

## 技术栈

Python 3.12 · LangGraph · Milvus（混合检索）· BGE-M3 · MinIO · MongoDB · FastAPI · Ragas · RapidOCR / Tesseract · Mathpix（公式识别）· Qwen 系列（OpenAI 兼容接口）

## 快速开始

1. 安装依赖并准备四个基础服务：Milvus、MongoDB、MinIO、OpenAI 兼容 LLM 网关。
2. 在 `knowledge/` 下创建 `.env`（参考下表，全部必填项以代码中 `os.getenv` 为准）：

| 环境变量 | 说明 |
| --- | --- |
| `OPENAI_API_KEY` / `OPENAI_API_BASE` | LLM 网关密钥与地址 |
| `LLM_DEFAULT_MODEL` / `VL_MODEL` / `ITEM_MODEL` | 对话 / 视觉 / 商品名识别模型 |
| `MILVUS_URL` | Milvus 地址，如 `http://localhost:19530` |
| `MONGO_URL` / `MONGO_DB_NAME` | MongoDB 连接串与库名 |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` / `MINIO_BUCKET_NAME` | MinIO 对象存储 |
| `MATHPIX_API_KEY` | Mathpix 公式识别（`app_id:app_key`），留空则禁用公式模块 |
| `CHUNKS_COLLECTION` / `ITEM_NAME_COLLECTION` / `EMBEDDING_DIM` | Milvus 集合与向量维度 |

3. 启动 API 服务后访问前端页面 `knowledge/front/import.html`（导入）与 `chat.html`（问答）。

## 评测体系

```bash
cd knowledge && .venv/Scripts/python -m evals.runner --limit 30   # 全量评测
python -m evals.check_env                                         # 环境自检
```

- `evals/golden_set/`：30 条中文评测集（含消歧义专项）+ 自动合成评测集
- `evals/calibration/`：裁判 LLM 人工校准（MAE / 一致率 / Pearson）
- `evals/diff_gate.py`：回归门禁（Faithfulness / Recall / 图片幻觉率阈值）
- 详细说明见 [evals/README.md](evals/README.md)

## 测试

```bash
pytest tests/ -v   # 评测指标与管线单测（mock，不依赖外部服务）
```
