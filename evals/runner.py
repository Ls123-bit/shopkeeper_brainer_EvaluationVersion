"""批量评测入口：遍历 golden set → 管道适配器 → 分层指标 → 报告。

用法（在仓库根目录运行）：
    python -m evals.runner --limit 5            # 小样冒烟
    python -m evals.runner --skip-ragas         # 只跑检索层指标，零 LLM 成本
    python -m evals.runner --provider local     # 临时切 Ollama 零成本档
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from evals import config
from evals.pipeline_adapter import run_pipeline_case  # 轻量导入：knowledge 全图在函数内延迟装载
from evals.retrieval_metrics import compute_retrieval_metrics
from evals.schema import EvalCase

_RETRIEVAL_KEYS = ("hit_rate", "recall_at_k", "mrr")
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


def _summarize(rows: list[dict]) -> dict[str, Any]:
    """对一批逐题结果计算均值汇总（无标注/失败用例自动不计入）。"""
    scored = [r for r in rows if "retrieval" in r]
    summary: dict[str, Any] = {key: _mean([r["retrieval"].get(key) for r in scored])
                               for key in _RETRIEVAL_KEYS}
    ragas_keys = sorted({k for r in rows for k in (r.get("ragas") or {})})
    for key in ragas_keys:
        summary[f"ragas_{key}"] = _mean([r.get("ragas", {}).get(key) for r in rows if "ragas" in r])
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


def run_evaluation(
    golden_set_path: str,
    limit: int | None = None,
    provider: str | None = None,
    skip_ragas: bool = False,
    only_ids: list[str] | None = None,
    merge_with: str | None = None,
    strong: bool = False,
) -> dict:
    """主流程：管道 → 检索层指标 →（可选）生成层四件套 → 汇总 → 报告。

    增量评测：only_ids 只跑子集；merge_with 指定历史报告 JSON，
    本次结果按 id 合并进去（新覆盖旧）后重新汇总，产出更新后的全量报告。
    strong=True 用升级档裁判（qwen-plus）打分，供 judge 校准对照。
    """
    # ragas 重依赖只在真正需要生成层时装载
    metrics = None
    score_case = None
    if not skip_ragas:
        from evals.ragas_metrics import build_metrics, score_case as _score_case

        metrics = build_metrics(provider=provider, strong=strong)
        score_case = _score_case

    cases = load_cases(golden_set_path, limit, only_ids)
    effective_provider = provider or config.EVAL_LLM_PROVIDER
    judge_model = (config.EVAL_STRONG_JUDGE_MODEL if strong else config.EVAL_JUDGE_MODEL) \
        if effective_provider != "local" else config.EVAL_OLLAMA_MODEL
    judge_desc = f"local/{config.EVAL_OLLAMA_MODEL}" if effective_provider == "local" \
        else f"dashscope/{judge_model}"
    print(f"评测开始：{len(cases)} 条 | provider={effective_provider} | skip_ragas={skip_ragas}")

    rows: list[dict] = []
    for i, case in enumerate(cases, 1):
        t0 = time.time()
        row: dict[str, Any] = {"id": case.id, "question": case.question, "tags": case.tags}
        try:
            pipe = run_pipeline_case(case)
        except Exception as e:
            row.update({"error": f"pipeline: {type(e).__name__}: {str(e)[:200]}",
                        "elapsed_s": round(time.time() - t0, 1)})
            rows.append(row)
            print(f"[{i}/{len(cases)}] {case.id} 管道失败：{row['error']}")
            continue

        retrieval = compute_retrieval_metrics(pipe["contexts"], case.gold_chunks)
        row.update({
            "retrieval": retrieval,
            "n_contexts": len(pipe["contexts"]),
            "contexts": pipe["contexts"],  # 存全文：离线复测/人工复核不用重跑管道
            "answer": pipe["answer"],
        })

        if metrics is not None:
            scores = score_case(
                metrics,
                question=case.question,
                answer=pipe["answer"],
                contexts=pipe["contexts"],
                ground_truth=case.ground_truth,
            )
            row["ragas"] = scores

        row["elapsed_s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(
            f"[{i}/{len(cases)}] {case.id} 完成 {row['elapsed_s']}s | "
            f"gold命中={retrieval['hit_rate']} recall@{retrieval['k']}={retrieval['recall_at_k']}"
        )

    summary = _summarize(rows)
    n_failed = len([r for r in rows if "error" in r])
    merged_from = None
    if merge_with:
        rows = _merge_with_previous(rows, merge_with)
        summary = _summarize(rows)
        merged_from = merge_with

    run_result = {
        "meta": {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "golden_set": golden_set_path,
            "n_cases": len(cases),  # 本次实际跑的条数（增量模式下只是子集）
            "provider": effective_provider,
            "judge_desc": judge_desc,
            "skip_ragas": skip_ragas,
            "web_search_enabled": config.EVAL_WEB_SEARCH_ENABLED,
            "case_timeout_s": int(os.getenv("EVAL_CASE_TIMEOUT_S", "240")),
            "only_ids": only_ids,  # None=全量
            "merged_from": merged_from,  # 增量合并的来源报告
            "n_pipeline_failed": n_failed,
        },
        "summary": summary,
        "cases": rows,
    }

    from evals.report import write_report

    paths = write_report(run_result)
    run_result["files"] = paths
    print("评测完成。报告：\n  " + "\n  ".join(paths.values()))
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
    args = parser.parse_args()
    only_ids = [s.strip() for s in args.only_ids.split(",")] if args.only_ids else None
    run_evaluation(args.golden_set, limit=args.limit,
                   provider=args.provider, skip_ragas=args.skip_ragas,
                   only_ids=only_ids, merge_with=args.merge_with, strong=args.strong)


if __name__ == "__main__":
    main()
