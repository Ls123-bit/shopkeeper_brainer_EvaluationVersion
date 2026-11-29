"""生成层 Ragas 指标（四件套，ragas 0.4.4 collections 新版 API）。

入参实测（勿凭旧版记忆修改）：
- Faithfulness.ascore(user_input, response, retrieved_contexts)
- AnswerRelevancy.ascore(user_input, response)        # embeddings 在构造时传入
- ContextPrecision.ascore(user_input, reference, retrieved_contexts)
- ContextRecall.ascore(user_input, retrieved_contexts, reference)

并发约定：四条指标在同一次 asyncio.run 的事件循环里 gather 并发打分——
InstructorLLM 底层的 AsyncOpenAI/httpx 客户端不能跨事件循环复用。
单指标失败记 None，不拖垮整条用例。
"""
from __future__ import annotations

import asyncio
from typing import Any

from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from evals import config
from evals.embeddings import get_eval_embeddings
from evals.llm_factory import get_judge


def build_metrics(provider: str | None = None, strong: bool = False) -> dict[str, Any]:
    """组装四件套；provider 供 CLI --provider 临时切换评审模型双轨，strong 用升级档裁判。"""
    judge = get_judge(provider=provider, strong=strong)
    embeddings = get_eval_embeddings()
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }
    if config.EVAL_PROMPT_LANG == "zh":
        # 中文指令覆盖（examples/output schema 保持英文，字段名不受影响）
        from evals.prompts_zh import apply_chinese_prompts

        apply_chinese_prompts(metrics)
    return metrics


def _metric_kwargs(name: str, question: str, answer: str, contexts: list[str], ground_truth: str) -> dict:
    if name == "faithfulness":
        return dict(user_input=question, response=answer, retrieved_contexts=contexts)
    if name == "answer_relevancy":
        return dict(user_input=question, response=answer)
    if name == "context_precision":
        return dict(user_input=question, reference=ground_truth, retrieved_contexts=contexts)
    if name == "context_recall":
        return dict(user_input=question, retrieved_contexts=contexts, reference=ground_truth)
    raise KeyError(name)


async def _score_all(metrics: dict, question: str, answer: str, contexts: list[str], ground_truth: str) -> dict:
    async def _one(name: str, metric: Any):
        try:
            result = await metric.ascore(
                **_metric_kwargs(name, question, answer, contexts, ground_truth)
            )
            return name, float(result.value)
        except Exception as e:  # 单指标失败不拖垮整条用例
            print(f"  [ragas] {name} 打分失败: {type(e).__name__}: {str(e)[:120]}")
            return name, None

    pairs = await asyncio.gather(*(_one(n, m) for n, m in metrics.items()))
    return dict(pairs)


async def ascore_case(
    metrics: dict[str, Any], *, question: str, answer: str, contexts: list[str], ground_truth: str
) -> dict[str, float | None]:
    """在调用方事件循环内对单条用例并发打四件套分；任一失败该项为 None。

    批量评测请复用同一事件循环连续 await 本函数，避免 AsyncOpenAI/httpx 客户端
    跨事件循环复用导致 Event loop is closed 或连接泄漏。

    消歧/拒答类用例没有检索上下文：依赖上下文的三个指标直接记 None
    （打分必然抛错，提前跳过保持报告干净），answer_relevancy 仍正常打分。
    """
    result: dict[str, float | None] = {}
    scored_metrics = dict(metrics)
    if not contexts:
        for name in ("faithfulness", "context_precision", "context_recall"):
            result[name] = None
            scored_metrics.pop(name, None)
    if scored_metrics:
        result.update(await _score_all(scored_metrics, question, answer, contexts, ground_truth))
    return {k: result.get(k) for k in metrics.keys()}


async def aclose_metrics(metrics: dict[str, Any] | None) -> None:
    """在同一事件循环退出前优雅关闭底层 AsyncOpenAI 客户端，避免连接泄漏。"""
    if not metrics:
        return
    closed_ids: set[int] = set()
    for metric in metrics.values():
        llm = getattr(metric, "llm", None)
        client = getattr(llm, "client", None)
        if client is None or id(client) in closed_ids:
            continue
        closed_ids.add(id(client))
        close_fn = getattr(client, "close", None) or getattr(client, "aclose", None)
        if callable(close_fn):
            try:
                maybe_coro = close_fn()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
            except Exception:
                pass


def score_case(
    metrics: dict[str, Any], *, question: str, answer: str, contexts: list[str], ground_truth: str
) -> dict[str, float | None]:
    """单题同步包装（兼容独立脚本/单测）；批量评测请使用 ascore_case 共享事件循环。"""
    return asyncio.run(
        ascore_case(
            metrics,
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
        )
    )
