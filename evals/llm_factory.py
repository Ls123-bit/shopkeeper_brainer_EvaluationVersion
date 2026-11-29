"""评审 LLM 双轨工厂（ragas 0.4.4 llm_factory + 原生 diskcache）。

实现要点：
- ragas 0.4.4 起主推 llm_factory(model, client, cache) -> InstructorLLM，
  collections 指标构造函数直接接收该产物（如 Faithfulness(llm=judge)）；
- DashScope / Ollama 都是 OpenAI 兼容协议，client 仅 base_url 不同，
  不引入 langchain-ollama 等新依赖；
- DiskCacheBackend 按「模型+输入」哈希落盘：同一输入只调用一次 LLM，
  消融实验/多轮对比省大量 token（EVAL_LLM_CACHE=false 可关）。
"""
from __future__ import annotations

import os

from openai import AsyncOpenAI
from ragas.cache import DiskCacheBackend
from ragas.llms import llm_factory

from evals import config


def _build_client(provider: str) -> AsyncOpenAI:
    """按提供方构造 OpenAI 兼容异步客户端。"""
    if provider == "local":  # Ollama：本地零成本档，key 固定为占位符
        return AsyncOpenAI(base_url=config.EVAL_OLLAMA_BASE_URL, api_key="ollama")
    if provider == "dashscope":  # 复用主工程 .env 的 OpenAI 兼容配置
        return AsyncOpenAI(
            base_url=os.getenv("OPENAI_API_BASE"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    raise ValueError(f"未知 EVAL_LLM_PROVIDER: {provider}（可选 dashscope | local）")


def get_judge(strong: bool = False, provider: str | None = None):
    """返回 ragas InstructorLLM 评审模型（含磁盘缓存）。

    strong=True 返回升级档模型（EVAL_STRONG_JUDGE_MODEL，qwen-plus），
    仅人工校准/对照实验用；provider 供 CLI --provider 临时覆盖。
    """
    provider = provider or config.EVAL_LLM_PROVIDER
    if provider == "local":
        model = config.EVAL_OLLAMA_MODEL
    else:
        model = config.EVAL_STRONG_JUDGE_MODEL if strong else config.EVAL_JUDGE_MODEL

    cache = DiskCacheBackend(str(config.RAGAS_CACHE_DIR)) if config.EVAL_LLM_CACHE else None
    # 剩余 kwargs 会被 adapter 折进 InstructorModelArgs（temperature/top_p/max_tokens）
    return llm_factory(
        model=model,
        provider="openai",
        client=_build_client(provider),
        cache=cache,
        max_tokens=config.EVAL_JUDGE_MAX_TOKENS,
    )
