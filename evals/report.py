"""评测报告生成（JSON 全量 + Markdown 摘要）。

每次运行输出 evals/reports/run_<时间戳>.json / .md：
- JSON：完整 run_result（逐题全字段，供二次分析）；
- Markdown：汇总表（检索层 / 生成层分开）+ 逐题明细（可展示、可贴面试材料）。
"""
from __future__ import annotations

import json
from typing import Any

from evals import config

_RETRIEVAL_KEYS = ("hit_rate", "recall_at_k", "mrr")
_RETRIEVAL_LABELS = {"hit_rate": "gold命中", "recall_at_k": "Recall@K", "mrr": "MRR"}
_RAGAS_LABELS = {
    "faithfulness": "忠实度",
    "answer_relevancy": "答案相关性",
    "context_precision": "上下文精确率",
    "context_recall": "上下文召回率",
}


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def _render_markdown(run_result: dict) -> str:
    meta, summary, cases = run_result["meta"], run_result["summary"], run_result["cases"]

    lines = [
        "# 掌柜智库 RAG 评测报告",
        "",
        f"- 运行时间：{meta['timestamp']}",
        f"- 评测集：`{meta['golden_set']}`（{meta['n_cases']} 条）",
        f"- 评审 LLM：{meta['judge_desc']}" + ("（--skip-ragas，未跑生成层）" if meta["skip_ragas"] else ""),
        f"- 用例超时：{meta['case_timeout_s']}s / 条",
        *( [f"- 本次仅跑 id：{', '.join(meta['only_ids'])}"] if meta.get("only_ids") else [] ),
        *( [f"- 增量合并自：`{meta['merged_from']}`"] if meta.get("merged_from") else [] ),
        "",
        "## 分层指标汇总",
        "",
        "| 层 | 指标 | 均值 |",
        "| --- | --- | --- |",
    ]
    for key in _RETRIEVAL_KEYS:
        lines.append(f"| 检索层（纯程序） | {_RETRIEVAL_LABELS[key]} | {_fmt(summary.get(key))} |")
    for key in _RAGAS_LABELS:
        if f"ragas_{key}" in summary:
            lines.append(f"| 生成层（LLM judge） | {_RAGAS_LABELS[key]} | {_fmt(summary.get(f'ragas_{key}'))} |")

    lines += [
        "",
        "## 逐题明细",
        "",
        "| id | tags | gold命中 | Recall@K | MRR | 忠实度 | 相关性 | 精确率 | 召回率 | 耗时s | 错误 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in cases:
        ret = c.get("retrieval") or {}
        rag = c.get("ragas") or {}
        lines.append(
            "| {id} | {tags} | {hit} | {recall} | {mrr} | {faith} | {rel} | {prec} | {rec} | {t} | {err} |".format(
                id=c.get("id", ""),
                tags=",".join(c.get("tags", [])) or "-",
                hit=_fmt(ret.get("hit_rate")),
                recall=_fmt(ret.get("recall_at_k")),
                mrr=_fmt(ret.get("mrr")),
                faith=_fmt(rag.get("faithfulness")),
                rel=_fmt(rag.get("answer_relevancy")),
                prec=_fmt(rag.get("context_precision")),
                rec=_fmt(rag.get("context_recall")),
                t=c.get("elapsed_s", "-"),
                err=(c.get("error") or "-")[:60],
            )
        )

    lines += ["", "## 逐题回答摘录", ""]
    for c in cases:
        answer = (c.get("answer") or "").replace("\n", " ")
        lines.append(f"- **{c.get('id')}**：{answer[:120]}{'…' if len(answer) > 120 else ''}")
    return "\n".join(lines) + "\n"


def write_report(run_result: dict) -> dict:
    """落盘 JSON + Markdown，返回 {json, markdown} 两个绝对路径。"""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    base = config.REPORTS_DIR / f"run_{run_result['meta']['timestamp']}"

    json_path = base.with_suffix(".json")
    md_path = base.with_suffix(".md")
    json_path.write_text(
        json.dumps(run_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(_render_markdown(run_result), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
