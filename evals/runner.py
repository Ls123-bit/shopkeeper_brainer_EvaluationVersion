"""批量评测入口：遍历 golden set → 管道适配器 → 分层指标 → 报告。

用法（在仓库根目录运行）：
    python -m evals.runner --limit 5            # 小样冒烟
    python -m evals.runner --skip-ragas         # 只跑检索层指标，零 LLM 成本
    python -m evals.runner --provider local     # 临时切 Ollama 零成本档
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from evals import config
from evals.business_metrics import (
    classify_gate_action,
    compute_gate_metrics,
    compute_image_metrics,
)
from evals.pipeline_adapter import run_gate_only_case, run_pipeline_case  # 轻量导入：knowledge 全图在函数内延迟装载
from evals.retrieval_metrics import compute_retrieval_metrics, is_refusal_answer
from evals.schema import EvalCase

_RETRIEVAL_KEYS = ("hit_rate", "recall_at_k", "recall_at_5", "recall_at_all", "mrr")
_RAGAS_KEYS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def load_cases(golden_set_path: str, limit: int | None = None,
               only_ids: list[str] | None = None) -> list[EvalCase]:
    """加载评测集（EvalCase 列表 JSON）。

    limit：只取前 N 条；only_ids：只跑指定 id（增量评测用）。
    传入不存在的 id 直接报错并列出全部合法 id，防手误。
    """
    raw = json.loads(Path(golden_set_path).read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw]
    if only_ids:
        all_ids = {c.id for c in cases}
        unknown = [i for i in only_ids if i not in all_ids]
        if unknown:
            raise ValueError(f"评测集中不存在这些 id: {unknown}；可用 id: {sorted(all_ids)}")
        id_set = set(only_ids)
        cases = [c for c in cases if c.id in id_set]
    return cases[:limit] if limit else cases


def _mean(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _is_unanswerable(row: dict) -> bool:
    return "unanswerable" in (row.get("tags") or [])


def _refusal_score(row: dict) -> float | None:
    """对 unanswerable 用例计算拒答正确性（1.0=正确拒答，0.0=未拒答/疑似幻觉）。"""
    if not _is_unanswerable(row) or "error" in row:
        return None
    if row.get("refusal_correct") is not None:
        return float(row["refusal_correct"])
    return 1.0 if is_refusal_answer(row.get("answer", "")) else 0.0


def _summarize_bucket(rows: list[dict]) -> dict[str, Any]:
    """对单批/单标签桶逐题结果计算均值汇总（无标注/失败用例自动不计入）。"""
    scored = [r for r in rows if "retrieval" in r]
    summary: dict[str, Any] = {
        key: _mean([r["retrieval"].get(key) for r in scored])
        for key in _RETRIEVAL_KEYS
    }
    ragas_keys = sorted({k for r in rows for k in (r.get("ragas") or {})})
    for key in ragas_keys:
        summary[f"ragas_{key}"] = _mean([r.get("ragas", {}).get(key) for r in rows if "ragas" in r])

    # 排除 unanswerable 后的可答题答案相关性，避免正确拒答（天然 0 分）拉偏全局均值
    if "answer_relevancy" in ragas_keys:
        answerable_rows = [r for r in rows if "ragas" in r and not _is_unanswerable(r)]
        summary["answerable_ragas_answer_relevancy"] = _mean(
            [r.get("ragas", {}).get("answer_relevancy") for r in answerable_rows]
        )

    # unanswerable 专属指标：拒答准确率
    refusal_vals = [_refusal_score(r) for r in rows]
    refusal_acc = _mean(refusal_vals)
    if refusal_acc is not None:
        summary["refusal_accuracy"] = refusal_acc

    # 图片链接幻觉专项指标（零 LLM 成本，对所有非 gate-only 用例自动生效）
    img_rows = [r["image_check"] for r in rows if r.get("image_check")]
    if img_rows:
        summary["image_grounding_rate"] = _mean([m.get("image_grounding_rate") for m in img_rows])
        summary["image_hallucination_rate"] = _mean([m.get("has_image_hallucination") for m in img_rows])
        summary["empty_image_block_rate"] = _mean([m.get("empty_image_block") for m in img_rows])

    # 商品消歧门控专项指标（对标注了 expected_gate 的用例自动生效）
    gate_rows = [r["gate"] for r in rows if r.get("gate")]
    if gate_rows:
        summary["gate_accuracy"] = _mean([g.get("gate_correct") for g in gate_rows])
        summary["false_block_rate"] = _mean([g.get("false_block") for g in gate_rows])
        summary["false_pass_rate"] = _mean([g.get("false_pass") for g in gate_rows])
        summary["item_match_rate"] = _mean([g.get("item_match") for g in gate_rows])
    return summary


def _summarize(rows: list[dict]) -> dict[str, Any]:
    """全局汇总 + 按 tags 分桶汇总（含 unanswerable 独立拒答准确率）。"""
    summary = _summarize_bucket(rows)
    all_tags = sorted({t for r in rows for t in (r.get("tags") or [])})
    if all_tags:
        by_tag: dict[str, dict[str, Any]] = {}
        for tag in all_tags:
            bucket = [r for r in rows if tag in (r.get("tags") or [])]
            by_tag[tag] = {"count": len(bucket), **_summarize_bucket(bucket)}
        summary["by_tag"] = by_tag
    return summary


def _merge_with_previous(rows: list[dict], merge_path: str) -> list[dict]:
    """把本次跑的逐题结果按 id 合并进历史报告（新结果覆盖同 id 旧结果）。

    用于增量评测：--only 只跑新增/重跑用例，再 --merge-with 上一份全量报告，
    得到更新后的全量视图，不必重跑全部旧用例。
    """
    prev = json.loads(Path(merge_path).read_text(encoding="utf-8"))
    by_id: dict[str, dict] = {}
    for r in prev.get("cases", []):
        by_id[r.get("id", "")] = r
    for r in rows:
        by_id[r.get("id", "")] = r
    return list(by_id.values())


def _build_base_row(
    case: EvalCase, pipe: dict[str, Any], gate_only: bool = False
) -> dict[str, Any]:
    retrieval = compute_retrieval_metrics(pipe["contexts"], case.gold_chunks)
    item_names = pipe.get("item_names") or []
    actual_gate = pipe.get("gate_action") or classify_gate_action(item_names, pipe.get("answer"))
    row: dict[str, Any] = {
        "id": case.id,
        "question": case.question,
        "tags": case.tags,
        "retrieval": retrieval,
        "n_contexts": len(pipe["contexts"]),
        "contexts": pipe["contexts"],  # 存全文：离线复测/人工复核不用重跑管道
        "answer": pipe["answer"],
        "item_names": item_names,
        "gate_action": actual_gate,
    }
    if not gate_only:
        row["image_check"] = compute_image_metrics(pipe["answer"], pipe["contexts"])
    gate_metrics = compute_gate_metrics(
        actual_gate, item_names, case.expected_gate, case.expected_items
    )
    if gate_metrics is not None:
        row["gate"] = gate_metrics
    if "unanswerable" in case.tags:
        row["refusal_correct"] = 1.0 if is_refusal_answer(pipe["answer"]) else 0.0
    return row


async def _run_cases_with_ragas(
    cases: list[EvalCase], provider: str | None, strong: bool
) -> list[dict]:
    """在单一事件循环内完成全部用例的管道调用与 Ragas 打分，避免 AsyncOpenAI 跨 loop 复用。"""
    from evals.ragas_metrics import aclose_metrics, ascore_case, build_metrics

    metrics = build_metrics(provider=provider, strong=strong)
    rows: list[dict] = []
    try:
        for i, case in enumerate(cases, 1):
            t0 = time.time()
            try:
                pipe = await asyncio.to_thread(run_pipeline_case, case)
            except Exception as e:
                row = {
                    "id": case.id,
                    "question": case.question,
                    "tags": case.tags,
                    "error": f"pipeline: {type(e).__name__}: {str(e)[:200]}",
                    "elapsed_s": round(time.time() - t0, 1),
                }
                rows.append(row)
                print(f"[{i}/{len(cases)}] {case.id} 管道失败：{row['error']}")
                continue

            row = _build_base_row(case, pipe)
            row["ragas"] = await ascore_case(
                metrics,
                question=case.question,
                answer=pipe["answer"],
                contexts=pipe["contexts"],
                ground_truth=case.ground_truth,
            )
            row["elapsed_s"] = round(time.time() - t0, 1)
            rows.append(row)
            ret = row["retrieval"]
            print(
                f"[{i}/{len(cases)}] {case.id} 完成 {row['elapsed_s']}s | "
                f"gold命中={ret['hit_rate']} recall@{ret['k']}={ret['recall_at_k']} "
                f"recall@5={ret['recall_at_5']}"
            )
    finally:
        await aclose_metrics(metrics)
    return rows


def _run_cases_retrieval_only(cases: list[EvalCase], gate_only: bool = False) -> list[dict]:
    """只跑检索层（--skip-ragas）或仅跑消歧门控（--gate-only），不加载 ragas 重依赖。"""
    rows: list[dict] = []
    for i, case in enumerate(cases, 1):
        t0 = time.time()
        try:
            pipe = run_gate_only_case(case) if gate_only else run_pipeline_case(case)
        except Exception as e:
            row = {
                "id": case.id,
                "question": case.question,
                "tags": case.tags,
                "error": f"pipeline: {type(e).__name__}: {str(e)[:200]}",
                "elapsed_s": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(f"[{i}/{len(cases)}] {case.id} 管道失败：{row['error']}")
            continue

        row = _build_base_row(case, pipe, gate_only=gate_only)
        row["elapsed_s"] = round(time.time() - t0, 1)
        rows.append(row)
        if gate_only and row.get("gate"):
            g = row["gate"]
            print(
                f"[{i}/{len(cases)}] {case.id} 完成 {row['elapsed_s']}s | "
                f"门控={g['actual_gate']}（预期={g['expected_gate']}） items={g['actual_items']}"
            )
        else:
            ret = row["retrieval"]
            print(
                f"[{i}/{len(cases)}] {case.id} 完成 {row['elapsed_s']}s | "
                f"gold命中={ret['hit_rate']} recall@{ret['k']}={ret['recall_at_k']} "
                f"recall@5={ret['recall_at_5']}"
            )
    return rows


def run_evaluation(
    golden_set_path: str,
    limit: int | None = None,
    provider: str | None = None,
    skip_ragas: bool = False,
    only_ids: list[str] | None = None,
    merge_with: str | None = None,
    strong: bool = False,
    gate_only: bool = False,
    baseline: str | None = None,
    gate: bool = False,
    max_drop: float | None = None,
) -> dict:
    """主流程：管道 → 检索层/业务专项指标 →（可选）生成层四件套 → 汇总 → Diff/门禁 → 报告。

    增量评测：only_ids 只跑子集；merge_with 指定历史报告 JSON，
    本次结果按 id 合并进去（新覆盖旧）后重新汇总，产出更新后的全量报告。
    strong=True 用升级档裁判（qwen-plus）打分，供 judge 校准对照。
    gate_only=True 仅运行前置商品名消歧门控节点（自动跳过 Ragas）。
    baseline 指定历史基线报告 JSON，自动生成 Baseline Diff 对比与逐题退化清单；
    gate=True 开启质量门禁检查（CLI 入口不通过时返回退出码 1）。
    """
    if gate_only:
        skip_ragas = True
    cases = load_cases(golden_set_path, limit, only_ids)
    effective_provider = provider or config.EVAL_LLM_PROVIDER
    judge_model = (config.EVAL_STRONG_JUDGE_MODEL if strong else config.EVAL_JUDGE_MODEL) \
        if effective_provider != "local" else config.EVAL_OLLAMA_MODEL
    judge_desc = f"local/{config.EVAL_OLLAMA_MODEL}" if effective_provider == "local" \
        else f"dashscope/{judge_model}"
    print(
        f"评测开始：{len(cases)} 条 | provider={effective_provider} | "
        f"skip_ragas={skip_ragas} | gate_only={gate_only}"
    )

    if skip_ragas:
        rows = _run_cases_retrieval_only(cases, gate_only=gate_only)
    else:
        rows = asyncio.run(_run_cases_with_ragas(cases, provider=provider, strong=strong))

    n_failed = len([r for r in rows if "error" in r])
    merged_from = None
    if merge_with:
        rows = _merge_with_previous(rows, merge_with)
        merged_from = merge_with
    summary = _summarize(rows)

    run_result = {
        "meta": {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "golden_set": golden_set_path,
            "n_cases": len(rows),  # 报告总条数（合并后为全量条数）
            "n_ran": len(cases),  # 本次实际执行的条数
            "provider": effective_provider,
            "judge_desc": judge_desc,
            "skip_ragas": skip_ragas,
            "gate_only": gate_only,
            "web_search_enabled": config.EVAL_WEB_SEARCH_ENABLED,
            "case_timeout_s": int(os.getenv("EVAL_CASE_TIMEOUT_S", "240")),
            "only_ids": only_ids,  # None=全量
            "merged_from": merged_from,  # 增量合并的来源报告
            "baseline": baseline,
            "gate_enabled": gate,
            "n_pipeline_failed": n_failed,
        },
        "summary": summary,
        "cases": rows,
    }

    if baseline or gate:
        from evals.diff_gate import compute_diff, evaluate_gate, load_report

        diff_result = None
        if baseline:
            diff_result = compute_diff(load_report(baseline), run_result, baseline_path=baseline)
            run_result["diff"] = diff_result
        if gate:
            run_result["gate"] = evaluate_gate(run_result, diff_result, max_drop=max_drop)

    from evals.report import write_report

    paths = write_report(run_result)
    run_result["files"] = paths
    print("评测完成。报告：\n  " + "\n  ".join(paths.values()))
    if run_result.get("gate"):
        g = run_result["gate"]
        if g["passed"]:
            print(f"质量门禁：PASS（全部 {len(g['checks'])} 项检查通过）")
        else:
            print("质量门禁：FAIL（阻断）")
            for msg in g["failures"]:
                print(f"  - {msg}")
    return run_result


def main() -> None:
    parser = argparse.ArgumentParser(description="掌柜智库 RAG 评测")
    parser.add_argument("--set", dest="golden_set",
                        default=str(config.GOLDEN_SET_DIR / "golden_set_v1.json"),
                        help="评测集 JSON 路径（EvalCase 列表）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟用）")
    parser.add_argument("--provider", choices=["dashscope", "local"], default=None,
                        help="临时覆盖评审 LLM 提供方（默认读 EVAL_LLM_PROVIDER）")
    parser.add_argument("--skip-ragas", action="store_true",
                        help="只跑检索层纯程序指标，不调用任何 LLM")
    parser.add_argument("--only", dest="only_ids", default=None,
                        help="只跑指定 id（逗号分隔），如 gm-014,hw-012")
    parser.add_argument("--merge-with", dest="merge_with", default=None,
                        help="历史报告 JSON 路径：本次结果按 id 合并进去（新覆盖旧），得到更新后的全量报告")
    parser.add_argument("--strong", action="store_true",
                        help="用升级档裁判（qwen-plus）打分，judge 校准对照用")
    parser.add_argument("--gate-only", action="store_true",
                        help="仅运行前置商品消歧门控节点（极速评测消歧准确率/误拦截率，自动跳过 Ragas）")
    parser.add_argument("--baseline", default=None,
                        help="基线报告 JSON 路径：自动生成 Baseline Diff 对比表与逐题退化清单")
    parser.add_argument("--gate", action="store_true",
                        help="开启质量门禁：低于绝对底线或相对基线回退超限时返回退出码 1（阻断 CI）")
    parser.add_argument("--max-drop", type=float, default=None,
                        help="相对基线最大允许回退幅度（默认读 EVAL_GATE_MAX_DROP=0.02）")
    args = parser.parse_args()
    only_ids = [s.strip() for s in args.only_ids.split(",")] if args.only_ids else None
    result = run_evaluation(args.golden_set, limit=args.limit,
                            provider=args.provider, skip_ragas=args.skip_ragas,
                            only_ids=only_ids, merge_with=args.merge_with,
                            strong=args.strong, gate_only=args.gate_only,
                            baseline=args.baseline, gate=args.gate, max_drop=args.max_drop)
    if args.gate and not (result.get("gate") or {}).get("passed", True):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
