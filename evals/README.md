# evals — 掌柜智库 RAG 评测套件（Ragas）

分层评测：**检索层**纯程序指标（gold-chunk 命中率 / Recall@5 / MRR，零 LLM 成本）
+ **生成层** Ragas 四件套（faithfulness / answer relevancy / context precision /
context recall，LLM-as-judge）。

## 模块结构

| 文件 | 职责 | 里程碑 |
| --- | --- | --- |
| `config.py` | 评测配置（`EVAL_*` 环境变量，复用 `knowledge/.env`） | 已完成 |
| `schema.py` | `EvalCase` 评测用例数据结构 | 已完成 |
| `golden_set/` | 手工评测集 30 条（**已起草，待人工审核定稿**） | M2 已起草 |
| `llm_factory.py` | 评审 LLM 双轨工厂（qwen-flash 默认 / Ollama 本地档） | 已完成（judge 冒烟待真实 API key） |
| `embeddings.py` | BGE-M3 → ragas 适配器 | 已完成（冒烟通过，1024 维稠密） |
| `pipeline_adapter.py` | 进程内直调查询管道（关 web 搜索、屏蔽 Mongo 副作用、单题超时保护） | 已完成 |
| `retrieval_metrics.py` | 检索层纯程序指标（gold命中/Recall@5/MRR） | 已完成（单测通过） |
| `ragas_metrics.py` | 生成层四件套（同事件循环并发打分，单指标失败不拖垮） | 已完成（待真实 key 验证） |
| `runner.py` | 批量评测 CLI 入口（--limit / --only / --merge-with / --skip-ragas / --provider） | 已完成（mock 干跑验证） |
| `report.py` | JSON + Markdown 报告（分层汇总 + 逐题明细） | 已完成 |
| `calibration.py` | judge 人工校准（make 生成打分表 / compare 算 MAE+一致率+Pearson） | 已完成 |
| `prompts_zh.py` | 指标中文 prompt 适配（`EVAL_PROMPT_LANG=zh` 默认开） | 已完成 |
| `synthesize.py` | TestsetGenerator 合成评测集（`python -m evals.synthesize --size 10`，走本地语料不依赖 Milvus） | 已完成 |
| `check_env.py` | 评测前置自检（占位符 + 四服务连通性，只打 ✓/✗ 不泄密） | 已完成 |
| 面试 QA 文档 | `../RAG评测面试QA.md`（项目根目录，含全部实战素材与启动手册） | 已完成 |

单测：`tests/test_evals_retrieval_metrics.py` + `tests/test_evals_runner_flow.py`（8 个用例，mock 管道、不连服务）。

## 评审 LLM 双轨

```
EVAL_LLM_PROVIDER=dashscope   # 默认档：qwen-flash，便宜中文好，跑一轮 30 题约几毛钱
EVAL_LLM_PROVIDER=local       # 零成本档：Ollama qwen2.5:7b（需自行安装），慢，配 diskcache
EVAL_STRONG_JUDGE_MODEL=qwen-plus  # 可选升级档，仅人工校准/对照实验用
```

## 运行

```bash
# 在仓库根目录，用 knowledge/.venv
python -m evals.runner --limit 5         # 小样冒烟
python -m evals.runner --skip-ragas      # 只跑检索层，零 LLM 成本
python -m evals.runner --provider local  # 临时切零成本档
```

## 增量添加评测用例

```bash
# 1. 向 golden_set_v1.json 追加 EvalCase（或新建 v2 文件，--set 指定）
# 2. 校验新用例（schema / id 唯一 / gold 片段能否命中语料）
python -m evals.verify_golden_set
# 3. 只跑新增的用例
python -m evals.runner --only gm-014,hw-012
# 4. 合并进上一份全量报告（按 id 新覆盖旧，汇总重算），得到更新后的全量视图
python -m evals.runner --only gm-014,hw-012 --merge-with evals/reports/run_xxx.json
```

重跑旧用例代价很低：ragas judge 结果有 diskcache（同输入只算一次 LLM），
真正重复开销只剩管道的回答生成。

## 首轮全量真实评测（2026-11-28，30 条全量，增量合并产出）

报告：`reports/run_20261128_191110.json/.md`。

| 层 | 指标 | 得分 |
| --- | --- | --- |
| 检索层（纯程序） | gold命中 / Recall@5 | 0.923 / 0.923 |
| 检索层（纯程序） | MRR | 0.801 |
| 生成层（LLM judge） | Faithfulness | 0.975 |
| 生成层（LLM judge） | Context Recall / Precision | 0.967 / 0.844 |
| 生成层（LLM judge） | Answer Relevancy | 0.753（拒答题天然低分拉低） |

失分点归因（全部有证据）：
- hw-004（F8 快捷键）：真实检索未命中，键盘快捷键 chunk 未进 top-5；
- hc-001（SIM 卡）：**语料切分缺口**——新 MinerU 解析的 H3C 手册只切出 5 块
  （封面/目录/CLI 命令），概述正文未入索引，gold 无处可命中；
- 拒答题（gm-013 等）：Answer Relevancy 天然低分，行为正确性看 Faithfulness。

## 图片幻觉治理与全量回归（2026-11-29，30 条全量）

基线：`reports/run_20261129_084208.json` → 治理后：`reports/run_20261129_133313.json`
（改动：`VL_MODEL` 切 `qwen3-vl-plus` + 历史 10 条 chunk 补图片描述重嵌入 + 收紧 `ANSWER_PROMPT` + `AnswerOutPutNode` 全文图片 URL 白名单后置校验与流式防闪现）。

| 指标 | 基线 (`084208`) | 治理后 (`133313`) | 变化 |
| --- | :---: | :---: | :---: |
| gold命中 / Recall@all | 0.923 | 0.923 | 持平 |
| MRR | 0.846 | 0.821 | -0.026（`hw-008/009` 外观图 chunk 补描述后排位提前，Recall 仍为 1.0） |
| 忠实度 (Faithfulness) | 0.917 | **0.958** | **+0.041** |
| 答案相关性（可答题 / 全量） | - / 0.855 | **0.900** / 0.811 | 全量受 `hw-011` 严格拒答拉低 |
| 图片溯源率 | 0.759 | **1.000** | **+0.241** |
| 图片幻觉率 | 0.233 | **0.000** | **-0.233（7 题全部清零）** |
| 空【图片】块率 | 0.033 | **0.000** | **-0.033（清零）** |

## 评测过程中发现的主工程隐患（未改动，建议后续修复）

1. 三路并行检索节点的错误/空结果路径 `return state`（完整状态字典），与其他路
   的精确更新在同 superstep 撞 key → `InvalidUpdateError`。评测沙箱已用
   「完整 state 返回→转空更新 {}」护栏绕过；主工程建议把错误路径改成 `return {}`。
2. `kb_item_names_v1` 存了 3 条重名商品记录（万用表历史导入），消歧反问会把同一
   商品列三遍，建议导入时去重。
3. ~~`/upload` 门口格式校验没注册 pdf/md 解析器~~ **已修复（2026-11-28）**：
   `upload_service.process_upload_file` 门口放行 `.pdf`/`.md`（`graph_native_exts`），
   entry_node 的专属路由（pdf_to_md/md_to_img）接手解析；异常格式拒绝行为不变（已回归验证）。
4. **商品名消歧门对"H3C LA2608"式问法不稳定**：抽取 LLM 会把类目词"室内无线网关"
   丢掉，`H3C LA2608` 对齐分只有 0.7221（<0.75 确认线，余量 0.028）；把类目词前置
   （"H3C 室内无线网关 LA2608"）抽取 6/6 稳定。建议消歧阈值校准集补这类样本。
5. ~~新 DashScope key 调 `qwen3-vl-flash` 返回 404 Model not exist~~ **已修复（2026-11-29）**：
   已将 `knowledge/.env` 中 `VL_MODEL` 切至 `qwen3-vl-plus`，通过 `knowledge/tools/backfill_image_desc.py`
   完成历史 10 个受影响 chunk 的补描述与重嵌入，并同步加固了 `md_to_img_node.py`（关闭 thinking、清洗换行、
   动态 MIME、统一降级文案），同时在 `query_prompt.py` 与 `AnswerOutPutNode` 落地了图片 URL 白名单后置校验与流式防闪现。
6. MinerU 新解析把 H3C 手册概述正文切丢（整本手册仅 5 块），见失分点 hc-001；
   建议核查 document_split_node 对"目录+CLI 命令块"密集文档的切分策略。

## 运行前置（E2E）

1. `.env` 中以下变量当前为脱敏占位符，需填真实值：`OPENAI_API_KEY`（401 已验证失效，
   顺带提醒等号后不要留空格）、`MILVUS_URL`、`MONGO_URL`、`MINIO_ENDPOINT/ACCESS_KEY/SECRET_KEY`；
   模型路径 `BGE_M3_PATH` / `BGE_RERANKER_LARGE` 已还原为 `F:\agent\` 下的真实目录；
2. Milvus / MongoDB 在线，评测语料已导入索引；
3. `EVAL_LLM_PROVIDER=local` 时需本机 Ollama + `qwen2.5:7b-instruct`。
