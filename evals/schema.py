"""评测数据结构定义。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """一条 golden set 评测用例（golden_set_v1.json 即 EvalCase 列表）。

    ground_truth（标准答案）必须经人工审核定稿后才作为评分基准；
    gold_chunks 用于检索层指标的命中判定（子串匹配检索返回的 chunk）。
    """

    id: str  # 命名约定：gm-xxx（万用表语料）/ hw-xxx（华为手册语料）
    question: str
    ground_truth: str
    gold_chunks: list[str] = Field(default_factory=list)  # 标准出处片段
    source_doc: str = ""  # 出处文档名
    tags: list[str] = Field(default_factory=list)  # normal / multi_constraint / unanswerable ...
