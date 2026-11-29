"""Baseline Diff 回归对比与自动化质量门禁（--baseline / --gate）。

能力：
1. 汇总级 Diff：计算 current 相对 baseline 的指标涨跌（自动区分「越高越好」与「越低越好」，
   并兼容旧版报告 JSON 字段名如 recall_at_k -> recall_at_all）；
2. 逐题退化清单（Regression Cases）：自动定位单题分数下降 >= 0.10、新增图片幻觉、
   或消歧门控由对变错的退化用例，同时给出显著提升用例；
3. 双保险质量门禁（evaluate_gate）：
   - 绝对底线检查（min / max 阈值，可在 config.py 或环境变量覆盖）；
   - 相对基线最大回退检查（默认允许恶化 <= 0.02）；
   未通过时 CLI 返回退出码 1，可直接对接 GitHub Actions / GitLab CI 阻断发布。

独立离线对比历史报告用法：
    python -m evals.diff_gate \
        --baseline evals/reports/run_20261128_191110.json \
        --current evals/reports/run_20261129_085003.json \
        --gate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals import config
from evals.business_metrics import compute_image_metrics

# (summary_key, 显示名, lower_is_better)
DIFF_METRICS: list[tuple[str, str, bool]] = [
    ("hit_rate", "gold命中", False),
    ("recall_at_all", "Recall@all", False),
    ("recall_at_5", "Recall@5", False),
    ("mrr", "MRR", False),
    ("ragas_faithfulness", "忠实度", False),
    ("answerable_ragas_answer_relevancy", "答案相关性（可答题）", False),
    ("ragas_answer_relevancy", "答案相关性（全量）", False),
    ("ragas_context_precision", "上下文精确率", False),
    ("ragas_context_recall", "上下文召回率", False),
    ("refusal_accuracy", "拒答准确率", False),
    ("image_grounding_rate", "图片溯源率", False),
    ("image_hallucination_rate", "图片幻觉率", True),
    ("empty_image_block_rate", "空【图片】块率", True),
    ("gate_accuracy", "消歧门控准确率", False),
    ("false_block_rate", "消歧误拦截率", True),
    ("false_pass_rate", "消歧误放行率", True),
    ("item_match_rate", "商品名命中率", False),
]

_METRIC_META: dict[str, tuple[str, bool]] = {k: (label, lib) for k, label, lib in DIFF_METRICS}

# 逐题对比时检查的核心单题指标：(显示名, 提取路径)
_CASE_HIGHER_METRICS: list[tuple[str, str, str]] = [
    ("Recall@all", "retrieval", "recall_at_all"),
    ("MRR", "retrieval", "mrr"),
    ("忠实度", "ragas", "faithfulness"),
    ("相关性", "ragas", "answer_relevancy"),
    ("精确率", "ragas", "context_precision"),
    ("召回率", "ragas", "context_recall"),
]


def _get_summary_metric(report: dict[str, Any], key: str) -> float | None:
    """从报告 summary 中提取指标，兼容旧版历史报告 JSON。"""
    summary = report.get("summary") or {}
    val = summary.get(key)
    if val is not None:
        return float(val)
    # 兼容旧报告：recall_at_all 回退读 recall_at_k
    if key == "recall_at_all" and summary.get("recall_at_k") is not None:
        return float(summary["recall_at_k"])
    # 兼容旧报告：若未跑图片专项，仅对实际保存了 contexts 的用例离线补算（早期报告无 contexts 则不误算）
    if key in ("image_grounding_rate", "image_hallucination_rate", "empty_image_block_rate"):
        if (report.get("meta") or {}).get("gate_only"):
            return None
        cases = [
            c for c in report.get("cases", [])
            if "error" not in c and (c.get("image_check") or ("contexts" in c and "answer" in c))
        ]
        if not cases:
            return None
        imgs = [c.get("image_check") or compute_image_metrics(c.get("answer", ""), c.get("contexts") or []) for c in cases]
        if key == "image_grounding_rate":
            vals = [m["image_grounding_rate"] for m in imgs if m.get("image_grounding_rate") is not None]
            return sum(vals) / len(vals) if vals else None
        if key == "image_hallucination_rate":
            vals = [float(m["has_image_hallucination"]) for m in imgs if m.get("has_image_hallucination") is not None]
            return sum(vals) / len(vals) if vals else None
        if key == "empty_image_block_rate":
            vals = [float(m["empty_image_block"]) for m in imgs if m.get("empty_image_block") is not None]
            return sum(vals) / len(vals) if vals else None
    return None


def _get_case_metric(case: dict[str, Any], section: str, field: str) -> float | None:
    sec = case.get(section) or {}
    val = sec.get(field)
    if val is None and section == "retrieval" and field == "recall_at_all":
        val = sec.get("recall_at_k")
    return float(val) if val is not None else None


def compute_diff(
    baseline_report: dict[str, Any],
    current_report: dict[str, Any],
    *,
    baseline_path: str = "",
    case_delta_threshold: float | None = None,
) -> dict[str, Any]:
    """计算 current 相对 baseline 的汇总 Diff 与逐题退化/提升清单。"""
    threshold = (
        config.EVAL_REGRESSION_CASE_DELTA
        if case_delta_threshold is None
        else case_delta_threshold
    )

    metrics_diff: dict[str, dict[str, Any]] = {}
    for key, label, lower_is_better in DIFF_METRICS:
        b_val = _get_summary_metric(baseline_report, key)
        c_val = _get_summary_metric(current_report, key)
        if b_val is None and c_val is None:
            continue
        delta = (c_val - b_val) if (b_val is not None and c_val is not None) else None
        # status: improved | regressed | unchanged | n/a
        if delta is None:
            status = "n/a"
        elif abs(delta) < 1e-6:
            status = "unchanged"
        else:
            is_better = (delta < 0) if lower_is_better else (delta > 0)
            status = "improved" if is_better else "regressed"
        metrics_diff[key] = {
            "label": label,
            "baseline": b_val,
            "current": c_val,
            "delta": delta,
            "lower_is_better": lower_is_better,
            "status": status,
        }

    # 逐题对比（按 id 对齐）
    base_by_id = {c.get("id", ""): c for c in baseline_report.get("cases", []) if c.get("id")}
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []

    for cur in current_report.get("cases", []):
        cid = cur.get("id", "")
        if not cid or cid not in base_by_id:
            continue
        base = base_by_id[cid]

        # 1. 检索/生成数值指标对比
        for label, section, field in _CASE_HIGHER_METRICS:
            b_v = _get_case_metric(base, section, field)
            c_v = _get_case_metric(cur, section, field)
            if b_v is None or c_v is None:
                continue
            d = c_v - b_v
            if d <= -threshold:
                regressions.append({
                    "id": cid,
                    "metric": label,
                    "baseline": b_v,
                    "current": c_v,
                    "delta": d,
                })
            elif d >= threshold:
                improvements.append({
                    "id": cid,
                    "metric": label,
                    "baseline": b_v,
                    "current": c_v,
                    "delta": d,
                })

        # 2. 图片幻觉新增/消除对比（仅当两份报告均具备 image_check 或 contexts 时对比）
        b_img = base.get("image_check") or (
            compute_image_metrics(base.get("answer", ""), base.get("contexts") or [])
            if ("contexts" in base and "answer" in base) else None
        )
        c_img = cur.get("image_check") or (
            compute_image_metrics(cur.get("answer", ""), cur.get("contexts") or [])
            if ("contexts" in cur and "answer" in cur) else None
        )
        if b_img and c_img:
            b_h = float(b_img.get("has_image_hallucination", 0.0))
            c_h = float(c_img.get("has_image_hallucination", 0.0))
            if c_h > b_h:
                regressions.append({
                    "id": cid,
                    "metric": "图片幻觉",
                    "baseline": b_h,
                    "current": c_h,
                    "delta": c_h - b_h,
                })
            elif c_h < b_h:
                improvements.append({
                    "id": cid,
                    "metric": "图片幻觉",
                    "baseline": b_h,
                    "current": c_h,
                    "delta": c_h - b_h,
                })

        # 3. 消歧门控退化/修复对比
        b_g = base.get("gate") or {}
        c_g = cur.get("gate") or {}
        if b_g.get("gate_correct") is not None and c_g.get("gate_correct") is not None:
            b_ok, c_ok = float(b_g["gate_correct"]), float(c_g["gate_correct"])
            if c_ok < b_ok:
                regressions.append({
                    "id": cid,
                    "metric": "消歧门控",
                    "baseline": b_ok,
                    "current": c_ok,
                    "delta": c_ok - b_ok,
                })
            elif c_ok > b_ok:
                improvements.append({
                    "id": cid,
                    "metric": "消歧门控",
                    "baseline": b_ok,
                    "current": c_ok,
                    "delta": c_ok - b_ok,
                })

    regressions.sort(key=lambda x: x["delta"])
    improvements.sort(key=lambda x: -x["delta"])

    return {
        "baseline_path": baseline_path,
        "baseline_timestamp": (baseline_report.get("meta") or {}).get("timestamp", ""),
        "case_delta_threshold": threshold,
        "metrics": metrics_diff,
        "regressions": regressions,
        "improvements": improvements,
    }


def evaluate_gate(
    current_report: dict[str, Any],
    diff: dict[str, Any] | None = None,
    *,
    max_drop: float | None = None,
    min_thresholds: dict[str, float] | None = None,
    max_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """执行双保险质量门禁（绝对底线 + 相对基线最大回退）。

    Returns:
        {passed: bool, max_drop: float, failures: list[str], checks: list[dict]}
    """
    allowed_drop = config.EVAL_GATE_MAX_DROP if max_drop is None else max_drop
    mins = config.EVAL_GATE_MIN_THRESHOLDS if min_thresholds is None else min_thresholds
    maxs = config.EVAL_GATE_MAX_THRESHOLDS if max_thresholds is None else max_thresholds

    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    # 1. 绝对下限（越高越好）
    for key, floor in mins.items():
        val = _get_summary_metric(current_report, key)
        if val is None:
            continue
        ok = val + 1e-9 >= floor
        label = _METRIC_META.get(key, (key, False))[0]
        checks.append({
            "type": "min_threshold",
            "metric": key,
            "label": label,
            "current": val,
            "threshold": floor,
            "passed": ok,
        })
        if not ok:
            failures.append(f"[绝对底线未达标] {label}({key}) = {val:.3f} < {floor:.3f}")

    # 2. 绝对上限（越低越好）
    for key, ceil in maxs.items():
        val = _get_summary_metric(current_report, key)
        if val is None:
            continue
        ok = val - 1e-9 <= ceil
        label = _METRIC_META.get(key, (key, True))[0]
        checks.append({
            "type": "max_threshold",
            "metric": key,
            "label": label,
            "current": val,
            "threshold": ceil,
            "passed": ok,
        })
        if not ok:
            failures.append(f"[绝对上限超标] {label}({key}) = {val:.3f} > {ceil:.3f}")

    # 3. 相对基线最大回退检查（针对核心门禁指标）
    if diff:
        core_keys = set(mins.keys()) | set(maxs.keys())
        for key, item in (diff.get("metrics") or {}).items():
            if key not in core_keys or item.get("delta") is None:
                continue
            delta = float(item["delta"])
            lower_is_better = bool(item["lower_is_better"])
            # 恶化幅度（正数表示变差）
            degradation = delta if lower_is_better else -delta
            ok = degradation - 1e-9 <= allowed_drop
            checks.append({
                "type": "relative_drop",
                "metric": key,
                "label": item["label"],
                "baseline": item["baseline"],
                "current": item["current"],
                "degradation": degradation,
                "max_drop": allowed_drop,
                "passed": ok,
            })
            if not ok:
                failures.append(
                    f"[相对基线回退超限] {item['label']}({key}): "
                    f"{item['baseline']:.3f} -> {item['current']:.3f}（恶化 {degradation:.3f} > 容忍 {allowed_drop:.3f}）"
                )

    return {
        "passed": len(failures) == 0,
        "max_drop": allowed_drop,
        "failures": failures,
        "checks": checks,
    }


def render_diff_gate_markdown(
    diff: dict[str, Any] | None = None,
    gate: dict[str, Any] | None = None,
) -> list[str]:
    """将 Diff 对比表、退化用例清单与质量门禁结果渲染为 Markdown 行列表。"""
    lines: list[str] = []

    if gate is not None:
        badge = "PASS（通过）" if gate["passed"] else "FAIL（阻断）"
        lines += [
            f"## 质量门禁结论：{badge}",
            "",
        ]
        if gate["failures"]:
            for msg in gate["failures"]:
                lines.append(f"- ❌ {msg}")
            lines.append("")
        else:
            lines.append(f"- ✅ 全部 {len(gate['checks'])} 项绝对底线与相对回退检查均通过（最大允许回退 `{gate['max_drop']:.3f}`）。")
            lines.append("")

    if diff is not None:
        base_label = diff.get("baseline_path") or diff.get("baseline_timestamp") or "baseline"
        lines += [
            "## Baseline Diff 回归对比",
            "",
            f"- 对比基线：`{base_label}`",
            "",
            "| 指标 | Baseline | Current | Δ 变化 | 趋势 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for item in (diff.get("metrics") or {}).values():
            b_s = "-" if item["baseline"] is None else f"{item['baseline']:.3f}"
            c_s = "-" if item["current"] is None else f"{item['current']:.3f}"
            d_s = "-" if item["delta"] is None else f"{item['delta']:+.3f}"
            trend_map = {
                "improved": "⬆️ 提升",
                "regressed": "⬇️ 退化",
                "unchanged": "➡️ 持平",
                "n/a": "-",
            }
            lines.append(
                f"| {item['label']} | {b_s} | {c_s} | {d_s} | {trend_map.get(item['status'], '-')} |"
            )

        regs = diff.get("regressions") or []
        if regs:
            lines += [
                "",
                f"### 退化用例清单（Regression Cases，阈值 ≥ {diff['case_delta_threshold']:.2f}）",
                "",
                "| id | 指标 | Baseline | Current | Δ 变化 |",
                "| --- | --- | --- | --- | --- |",
            ]
            for r in regs:
                lines.append(
                    f"| {r['id']} | {r['metric']} | {r['baseline']:.3f} | {r['current']:.3f} | {r['delta']:+.3f} |"
                )

        imps = diff.get("improvements") or []
        if imps:
            lines += [
                "",
                f"### 显著提升用例（Improvements，阈值 ≥ {diff['case_delta_threshold']:.2f}）",
                "",
                "| id | 指标 | Baseline | Current | Δ 变化 |",
                "| --- | --- | --- | --- | --- |",
            ]
            for im in imps:
                lines.append(
                    f"| {im['id']} | {im['metric']} | {im['baseline']:.3f} | {im['current']:.3f} | {im['delta']:+.3f} |"
                )
        lines.append("")

    return lines


def load_report(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="掌柜智库 RAG 离线 Baseline Diff 与质量门禁")
    parser.add_argument("--baseline", required=True, help="基线报告 JSON 路径")
    parser.add_argument("--current", required=True, help="当前报告 JSON 路径")
    parser.add_argument("--gate", action="store_true", help="开启质量门禁（不通过时退出码 1）")
    parser.add_argument("--max-drop", type=float, default=None, help="相对基线最大允许回退幅度（默认 0.02）")
    parser.add_argument("--out", default=None, help="可选：把 Markdown Diff 报告写入指定路径")
    args = parser.parse_args()

    base_report = load_report(args.baseline)
    cur_report = load_report(args.current)
    diff = compute_diff(base_report, cur_report, baseline_path=args.baseline)
    gate = evaluate_gate(cur_report, diff, max_drop=args.max_drop) if args.gate else None

    md = "\n".join(render_diff_gate_markdown(diff, gate))
    print(md)
    if args.out:
        Path(args.out).write_text(md + "\n", encoding="utf-8")
        print(f"Diff 报告已写入：{args.out}")
    if gate is not None and not gate["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
