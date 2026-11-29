"""评测全局配置。

约定：
- 复用 knowledge/.env 作为唯一配置来源（DashScope key / MILVUS_URL 等主工程变量直接可用）；
- 评测专属变量以 EVAL_ 前缀写入环境或 .env，不配则走代码内默认值；
- 评测代码只读主工程配置，不改写。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

EVALS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALS_DIR.parent
KNOWLEDGE_DIR = REPO_ROOT / "knowledge"
GOLDEN_SET_DIR = EVALS_DIR / "golden_set"
REPORTS_DIR = EVALS_DIR / "reports"

# 复用主工程 .env（其中的 OPENAI_API_KEY / OPENAI_API_BASE / MILVUS_URL 等）
load_dotenv(KNOWLEDGE_DIR / ".env")

# ragas 默认匿名遥测，评测环境一律关闭
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

# ---- 评审 LLM（双轨可插拔）----
# dashscope：默认档，复用主工程 DashScope key；qwen-flash 便宜、中文好，跑一轮 30 题约几毛钱
# local    ：零成本档，走 Ollama 的 OpenAI 兼容端点（8GB 显存与 BGE-M3/reranker 共享，慢，
#            配合 diskcache 与断点续跑使用）
EVAL_LLM_PROVIDER: str = os.getenv("EVAL_LLM_PROVIDER", "dashscope")  # dashscope | local
EVAL_JUDGE_MODEL: str = os.getenv("EVAL_JUDGE_MODEL", "qwen-flash")
EVAL_STRONG_JUDGE_MODEL: str = os.getenv("EVAL_STRONG_JUDGE_MODEL", "qwen-plus")  # 校准/对照用
# judge 打分输出上限：英文指令 1024 够用，中文指令的陈述句更啰嗦（长答案实测 2048 仍会截断）
EVAL_JUDGE_MAX_TOKENS: int = int(os.getenv("EVAL_JUDGE_MAX_TOKENS", "4096"))
EVAL_OLLAMA_BASE_URL: str = os.getenv("EVAL_OLLAMA_BASE_URL", "http://localhost:11434/v1")
EVAL_OLLAMA_MODEL: str = os.getenv("EVAL_OLLAMA_MODEL", "qwen2.5:7b-instruct")

# ---- 查询管道评测开关 ----
# 评测要控制变量：web 搜索结果不可复现且污染检索归因，默认关闭
EVAL_WEB_SEARCH_ENABLED: bool = os.getenv("EVAL_WEB_SEARCH_ENABLED", "false") == "true"

# ---- Ragas ----
# judge 结果磁盘缓存：同一 (query+上下文+回答+评分prompt) 只算一次，消融实验收益大
EVAL_LLM_CACHE: bool = os.getenv("EVAL_LLM_CACHE", "true") == "true"
RAGAS_CACHE_DIR: Path = EVALS_DIR / ".ragas_cache"
# 评测 prompt 语言：zh = 中文指令（M3 适配，只翻 instruction、不动 schema/examples），en = ragas 默认英文
EVAL_PROMPT_LANG: str = os.getenv("EVAL_PROMPT_LANG", "zh")

# ---- 质量门禁默认阈值（--gate 使用，均支持环境变量覆盖）----
# 相对基线最大允许恶化幅度（2% = 0.02）
EVAL_GATE_MAX_DROP: float = float(os.getenv("EVAL_GATE_MAX_DROP", "0.02"))
# 逐题退化清单触发阈值（单题任意核心指标下降 >= 0.10 即列入退化清单）
EVAL_REGRESSION_CASE_DELTA: float = float(os.getenv("EVAL_REGRESSION_CASE_DELTA", "0.10"))
# 绝对底线：越高越好（min） / 越低越好（max）
EVAL_GATE_MIN_THRESHOLDS: dict[str, float] = {
    "recall_at_all": float(os.getenv("EVAL_GATE_MIN_RECALL", "0.85")),
    "ragas_faithfulness": float(os.getenv("EVAL_GATE_MIN_FAITHFULNESS", "0.85")),
    "refusal_accuracy": float(os.getenv("EVAL_GATE_MIN_REFUSAL", "0.70")),
    "gate_accuracy": float(os.getenv("EVAL_GATE_MIN_GATE_ACC", "0.80")),
}
EVAL_GATE_MAX_THRESHOLDS: dict[str, float] = {
    "image_hallucination_rate": float(os.getenv("EVAL_GATE_MAX_IMG_HALLUCINATION", "0.10")),
    "false_block_rate": float(os.getenv("EVAL_GATE_MAX_FALSE_BLOCK", "0.20")),
}
