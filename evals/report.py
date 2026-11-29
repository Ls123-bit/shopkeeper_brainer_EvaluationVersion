"""评测报告生成（JSON 全量 + Markdown 摘要）。

每次运行输出 evals/reports/run_<时间戳>.json / .md：
- JSON：完整 run_result（逐题全字段，供二次分析）；
- Markdown：汇总表（检索层 / 生成层分开）+ 逐题明细（可展示、可贴面试材料）。
"""
from __future__ import annotations

import json
from typing import Any

from evals import config

_RETRIEVAL_KEYS = ("hit_rate", "recall_at_all", "recall_at_5", "mrr")
_RETRIEVAL_LABELS = {
    "hit_rate": "gold命中",
    "recall_at_all": "Recall@all（对齐精排）",
    "recall_at_5": "Recall@5",
    "mrr": "MRR",
}
_RAGAS_LABELS = {
    "faithfulness": "忠实度",
    "answer_relevancy": "答案相关性（全量）",
    "context_precision": "上下文精确率",
    "context_recall": "上下文召回率",
}


_IMAGE_LABELS = {
    "image_grounding_rate": "图片溯源率（有图回答）",
    "image_hallucination_rate": "图片幻觉率（含伪造URL）",
    "empty_image_block_rate": "空【图片】块瑕疵率",
}
_GATE_LABELS = {
    "gate_accuracy": "门控准确率（pass/clarify/reject）",
    "false_block_rate": "误拦截率（应放行却被拦）",
    "false_pass_rate": "误放行率（应拦截却放行）",
    "item_match_rate": "商品名命中率",
}


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def _render_markdown(run_result: dict) -> str:
    meta, summary, cases = run_result["meta"], run_result["summary"], run_result["cases"]
    gate_only = bool(meta.get("gate_only"))

    lines = [
        "# 掌柜智库 RAG 评测报告" + ("（商品消歧门控专项）" if gate_only else ""),
        "",
        f"- 运行时间：{meta['timestamp']}",
        f"- 评测集：`{meta['golden_set']}`（{meta['n_cases']} 条）",
        *( ["- 运行模式：`--gate-only`（仅前置商品消歧门控）"] if gate_only else [] ),
        f"- 评审 LLM：{meta['judge_desc']}" + ("（--skip-ragas，未跑生成层）" if meta["skip_ragas"] else ""),
        f"- 用例超时：{meta['case_timeout_s']}s / 条",
        *( [f"- 本次仅跑 id：{', '.join(meta['only_ids'])}"] if meta.get("only_ids") else [] ),
        *( [f"- 增量合并自：`{meta['merged_from']}`"] if meta.get("merged_from") else [] ),
        *( [f"- 对比基线：`{meta['baseline']}`"] if meta.get("baseline") else [] ),
        "",
    ]
    if run_result.get("diff") or run_result.get("gate"):
        from evals.diff_gate import render_diff_gate_markdown

        lines += render_diff_gate_markdown(run_result.get("diff"), run_result.get("gate"))

    lines += [
        "## 分层指标汇总",
        "",
        "| 层 | 指标 | 均值 |",
        "| --- | --- | --- |",
    ]
    if not gate_only:
        for key in _RETRIEVAL_KEYS:
            val = summary.get(key)
            if val is None and key == "recall_at_all":
                val = summary.get("recall_at_k")  # 兼容历史报告字段
            lines.append(f"| 检索层（纯程序） | {_RETRIEVAL_LABELS[key]} | {_fmt(val)} |")
        for key in _RAGAS_LABELS:
            if f"ragas_{key}" in summary:
                lines.append(f"| 生成层（LLM judge） | {_RAGAS_LABELS[key]} | {_fmt(summary.get(f'ragas_{key}'))} |")
        if "answerable_ragas_answer_relevancy" in summary:
            lines.append(
                f"| 生成层（仅可答题） | 答案相关性（排除拒答题） | "
                f"{_fmt(summary.get('answerable_ragas_answer_relevancy'))} |"
            )
        if "refusal_accuracy" in summary:
            lines.append(
                f"| 拒答专项（unanswerable） | 拒答准确率 | {_fmt(summary.get('refusal_accuracy'))} |"
            )
        for key, label in _IMAGE_LABELS.items():
            if key in summary:
                lines.append(f"| 图片专项（纯程序） | {label} | {_fmt(summary.get(key))} |")

    for key, label in _GATE_LABELS.items():
        if key in summary:
            lines.append(f"| 消歧门控（纯程序） | {label} | {_fmt(summary.get(key))} |")

    by_tag = summary.get("by_tag") or {}
    if by_tag:
        lines += ["", "## 按标签分桶汇总（By Tag）", ""]
        if gate_only:
            lines += [
                "| tag | 条数 | 门控准确率 | 误拦截率 | 误放行率 | 商品名命中率 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for tag, bucket in by_tag.items():
                lines.append(
                    "| {tag} | {cnt} | {acc} | {fb} | {fp} | {im} |".format(
                        tag=tag,
                        cnt=bucket.get("count", 0),
                        acc=_fmt(bucket.get("gate_accuracy")),
                        fb=_fmt(bucket.get("false_block_rate")),
                        fp=_fmt(bucket.get("false_pass_rate")),
                        im=_fmt(bucket.get("item_match_rate")),
                    )
                )
        else:
            lines += [
                "| tag | 条数 | gold命中 | Recall@all | Recall@5 | MRR | 忠实度 | 相关性 | 精确率 | 召回率 | 拒答准确率 | 图幻觉率 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for tag, bucket in by_tag.items():
                lines.append(
                    "| {tag} | {cnt} | {hit} | {r_all} | {r5} | {mrr} | {faith} | {rel} | {prec} | {rec} | {ref} | {ih} |".format(
                        tag=tag,
                        cnt=bucket.get("count", 0),
                        hit=_fmt(bucket.get("hit_rate")),
                        r_all=_fmt(bucket.get("recall_at_all") if bucket.get("recall_at_all") is not None else bucket.get("recall_at_k")),
                        r5=_fmt(bucket.get("recall_at_5")),
                        mrr=_fmt(bucket.get("mrr")),
                        faith=_fmt(bucket.get("ragas_faithfulness")),
                        rel=_fmt(bucket.get("ragas_answer_relevancy")),
                        prec=_fmt(bucket.get("ragas_context_precision")),
                        rec=_fmt(bucket.get("ragas_context_recall")),
                        ref=_fmt(bucket.get("refusal_accuracy")),
                        ih=_fmt(bucket.get("image_hallucination_rate")),
                    )
                )

    lines += ["", "## 逐题明细", ""]
    if gate_only:
        lines += [
            "| id | tags | 预期门控 | 实际门控 | 门控正确 | 商品名命中 | 确认商品名 | 耗时s | 错误 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for c in cases:
            g = c.get("gate") or {}
            items_str = "、".join(g.get("actual_items") or c.get("item_names") or []) or "-"
            lines.append(
                "| {id} | {tags} | {exp} | {act} | {ok} | {im} | {items} | {t} | {err} |".format(
                    id=c.get("id", ""),
                    tags=",".join(c.get("tags", [])) or "-",
                    exp=g.get("expected_gate", "-"),
                    act=g.get("actual_gate", c.get("gate_action", "-")),
                    ok=_fmt(g.get("gate_correct")),
                    im=_fmt(g.get("item_match")),
                    items=items_str[:40],
                    t=c.get("elapsed_s", "-"),
                    err=(c.get("error") or "-")[:60],
                )
            )
    else:
        lines += [
            "| id | tags | gold命中 | Recall@all | Recall@5 | MRR | 忠实度 | 相关性 | 精确率 | 召回率 | 拒答 | 图幻觉 | 耗时s | 错误 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for c in cases:
            ret = c.get("retrieval") or {}
            rag = c.get("ragas") or {}
            img = c.get("image_check") or {}
            r_all = ret.get("recall_at_all") if ret.get("recall_at_all") is not None else ret.get("recall_at_k")
            lines.append(
                "| {id} | {tags} | {hit} | {r_all} | {r5} | {mrr} | {faith} | {rel} | {prec} | {rec} | {ref} | {ih} | {t} | {err} |".format(
                    id=c.get("id", ""),
                    tags=",".join(c.get("tags", [])) or "-",
                    hit=_fmt(ret.get("hit_rate")),
                    r_all=_fmt(r_all),
                    r5=_fmt(ret.get("recall_at_5")),
                    mrr=_fmt(ret.get("mrr")),
                    faith=_fmt(rag.get("faithfulness")),
                    rel=_fmt(rag.get("answer_relevancy")),
                    prec=_fmt(rag.get("context_precision")),
                    rec=_fmt(rag.get("context_recall")),
                    ref=_fmt(c.get("refusal_correct")),
                    ih=_fmt(img.get("has_image_hallucination")),
                    t=c.get("elapsed_s", "-"),
                    err=(c.get("error") or "-")[:60],
                )
            )

    # 若存在图片幻觉或空【图片】块，单独列出异常明细便于排查
    img_issues = [
        c for c in cases
        if (c.get("image_check") or {}).get("hallucinated_urls")
        or (c.get("image_check") or {}).get("empty_image_block")
    ]
    if img_issues:
        lines += ["", "## 图片链接异常明细", ""]
        for c in img_issues:
            img = c["image_check"]
            if img.get("hallucinated_urls"):
                lines.append(f"- **{c.get('id')}** 未溯源图片链接：`{', '.join(img['hallucinated_urls'])}`")
            if img.get("empty_image_block"):
                lines.append(f"- **{c.get('id')}** 输出了空的 `【图片】` 区块")

    lines += ["", "## 逐题回答摘录", ""]
    for c in cases:
        answer = (c.get("answer") or "").replace("\n", " ")
        lines.append(f"- **{c.get('id')}**：{answer[:120]}{'…' if len(answer) > 120 else ''}")
    return "\n".join(lines) + "\n"


def write_report(run_result: dict) -> dict:
    """落盘 JSON + Markdown，并自动刷新零依赖交互式 HTML 看板。"""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    base = config.REPORTS_DIR / f"run_{run_result['meta']['timestamp']}"

    json_path = base.with_suffix(".json")
    md_path = base.with_suffix(".md")
    json_path.write_text(
        json.dumps(run_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(_render_markdown(run_result), encoding="utf-8")

    paths = {"json": str(json_path), "markdown": str(md_path)}
    try:
        from evals.dashboard import build_dashboard

        dash_path = build_dashboard(reports_dir=config.REPORTS_DIR)
        paths["dashboard"] = str(dash_path)
    except Exception as e:
        print(f"  [dashboard] 看板自动刷新失败（不影响主报告）：{type(e).__name__}: {str(e)[:120]}")
    return paths
