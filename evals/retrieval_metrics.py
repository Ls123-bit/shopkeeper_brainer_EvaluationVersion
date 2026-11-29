"""检索层纯程序指标（零 LLM 成本，分层评测思想）。

指标定义（单条用例粒度，跨用例均值由 runner 汇总）：
- recall_at_k：命中的 gold_chunk 占比；gold_chunks 以「标准片段子串命中于
  检索返回 chunk 原文」判定（忽略大小写与首尾空白）；
- hit_rate：用例级二值——命中任意一条 gold_chunk 记 1，否则 0；
- mrr：首个 gold_chunk 命中位次的倒数排名（1/rank，未命中为 0）。

与 knowledge/test/threshold 评测台（商品名阈值三步法）一脉相承：
检索问题用程序算，不烧 LLM。
"""
from __future__ import annotations


def _normalize(text: str) -> str:
    return (text or "").strip().lower()


def _first_hit_rank(retrieved: list[str], norm_gold: list[str]) -> int:
    """首个命中 gold 的 chunk 位次（1-based），未命中返回 0。"""
    for idx, chunk in enumerate(retrieved, start=1):
        chunk_norm = _normalize(chunk)
        if any(g in chunk_norm for g in norm_gold):
            return idx
    return 0


def compute_retrieval_metrics(
    retrieved_chunks: list[str], gold_chunks: list[str], k: int = 5
) -> dict:
    """对单条用例计算检索层指标。

    Args:
        retrieved_chunks: 管道返回的检索 chunk 原文列表（按相关性排序）。
        gold_chunks: 人工标注的标准出处片段（子串匹配用）。
        k: 只在 top-k 内判定（与管道 rerank 截断口径一致）。

    Returns:
        {hit_rate, recall_at_k, mrr, k}；无 gold 标注时三个指标均为 None（不计入均值）。
    """
    gold = [g for g in (_normalize(x) for x in (gold_chunks or [])) if g]
    if not gold:
        return {"hit_rate": None, "recall_at_k": None, "mrr": None, "k": k}

    retrieved = list(retrieved_chunks or [])[:k]
    retrieved_norm = [_normalize(c) for c in retrieved]

    rank = _first_hit_rank(retrieved_norm, gold)
    hits = sum(1 for g in gold if any(g in c for c in retrieved_norm))

    return {
        "hit_rate": 1.0 if rank > 0 else 0.0,
        "recall_at_k": hits / len(gold),
        "mrr": 1.0 / rank if rank else 0.0,
        "k": k,
    }
