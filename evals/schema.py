"""评测数据结构定义。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """一条评测用例（golden_set_v1.json / disambiguation_v1.json 即 EvalCase 列表）。

    ground_truth（标准答案）必须经人工审核定稿后才作为评分基准；
    gold_chunks 用于检索层指标的命中判定（子串匹配检索返回的 chunk）；
    expected_gate / expected_items 为可选字段，供商品消歧门控专项评测使用。
    """

    id: str  # 命名约定：gm-xxx / hw-xxx / hc-xxx / hk-xxx / dis-xxx
    question: str
    ground_truth: str = ""
    gold_chunks: list[str] = Field(default_factory=list)  # 标准出处片段
    source_doc: str = ""  # 出处文档名
    tags: list[str] = Field(default_factory=list)  # normal / multi_constraint / unanswerable / short_name ...
    expected_gate: Literal["pass", "clarify", "reject"] | None = None  # 预期消歧门控动作
    expected_items: list[str] = Field(default_factory=list)  # 预期确认的库内商品名（pass 时校验）
