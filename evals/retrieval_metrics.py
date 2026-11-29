"""检索层纯程序指标与拒答判定（零 LLM 成本，分层评测思想）。

指标定义（单条用例粒度，跨用例均值由 runner 汇总）：
- recall_at_k：命中的 gold_chunk 占比；gold_chunks 以「标准片段子串命中于
  检索返回 chunk 原文」判定（忽略大小写与首尾空白）；
- hit_rate：用例级二值——命中任意一条 gold_chunk 记 1，否则 0；
- mrr：首个 gold_chunk 命中位次的倒数排名（1/rank，未命中为 0）；
- recall_at_5 / recall_at_all：同时报告固定 top-5 截断与全量 reranked_docs 召回率，
  解决主链路动态截断（min_top_k=3, max_top_k=10）与静态 @5 的口径对齐问题。

与 knowledge/test/threshold 评测台（商品名阈值三步法）一脉相承：
检索与拒答行为优先用程序算，不烧 LLM。
"""
from __future__ import annotations

import re

_REFUSAL_PATTERNS = (
    r"未提及",
    r"没有提及",
    r"未检索到",
    r"没有检索到",
    r"未找到相关",
    r"没有找到相关",
    r"均未包含",
    r"未包含.*信息",
    r"没有提供.*信息",
    r"未提供.*信息",
    r"暂无相关",
    r"无法回答",
    r"无法确定",
    r"无法提供",
    r"无法识别.*产品",
    r"不确定您指的是哪款产品",
    r"参考内容中?(?:并)?无",
    r"文档中?(?:均)?未",
    r"说明书中?(?:均)?未",
)
_REFUSAL_REGEX = re.compile("|".join(_REFUSAL_PATTERNS))


def is_refusal_answer(answer: str) -> bool:
    """判断模型回答是否为「未找到/拒答/消歧反问」行为（用于 unanswerable 拒答准确率统计）。"""
    text = (answer or "").strip()
    if not text:
        return True
    return bool(_REFUSAL_REGEX.search(text))


def _normalize(text: str) -> str:
    return (text or "").strip().lower()


def _first_hit_rank(retrieved: list[str], norm_gold: list[str]) -> int:
    """首个命中 gold 的 chunk 位次（1-based），未命中返回 0。"""
    for idx, chunk in enumerate(retrieved, start=1):
        chunk_norm = _normalize(chunk)
        if any(g in chunk_norm for g in norm_gold):
            return idx
    return 0


def _recall_for_slice(retrieved_norm: list[str], norm_gold: list[str]) -> float:
    hits = sum(1 for g in norm_gold if any(g in c for c in retrieved_norm))
    return hits / len(norm_gold)


def compute_retrieval_metrics(
    retrieved_chunks: list[str], gold_chunks: list[str], k: int | None = None
) -> dict:
    """对单条用例计算检索层指标。

    Args:
        retrieved_chunks: 管道返回的检索 chunk 原文列表（按相关性排序）。
        gold_chunks: 人工标注的标准出处片段（子串匹配用）。
        k: 截断位次。默认 None 时自动对齐 reranked_docs 实际返回长度（Recall@all），
           避免主链路动态截断（3~10 条）与硬编码 k=5 的口径错位；显式传入 int 时按 top-k 截断。

    Returns:
        {hit_rate, recall_at_k, recall_at_5, recall_at_all, mrr, k, n_retrieved}；
        无 gold 标注时数值指标均为 None（不计入均值）。
    """
    all_retrieved = list(retrieved_chunks or [])
    n_retrieved = len(all_retrieved)
    effective_k = n_retrieved if k is None else k

    gold = [g for g in (_normalize(x) for x in (gold_chunks or [])) if g]
    if not gold:
        return {
            "hit_rate": None,
            "recall_at_k": None,
            "recall_at_5": None,
            "recall_at_all": None,
            "mrr": None,
            "k": effective_k,
            "n_retrieved": n_retrieved,
        }

    all_norm = [_normalize(c) for c in all_retrieved]
    top_k_norm = all_norm[:effective_k]
    top_5_norm = all_norm[:5]

    rank = _first_hit_rank(top_k_norm, gold)

    return {
        "hit_rate": 1.0 if rank > 0 else 0.0,
        "recall_at_k": _recall_for_slice(top_k_norm, gold),
        "recall_at_5": _recall_for_slice(top_5_norm, gold),
        "recall_at_all": _recall_for_slice(all_norm, gold),
        "mrr": 1.0 / rank if rank else 0.0,
        "k": effective_k,
        "n_retrieved": n_retrieved,
    }
