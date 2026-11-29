"""M3b：judge 人工校准工具。

流程（对应豆包文章的「小裁判模型 + 人工校准」方法）：
1. 生成打分表：
   python -m evals.calibration make --report evals/reports/run_20261128_191110.json \
       --metric faithfulness --size 10
   → evals/calibration/human_scores_<metric>.csv
   （utf-8-sig 编码，Excel 直接打开不乱码；human_<metric> 列留空由人填）
2. 人工给分：打开 CSV，按 0 / 0.5 / 1 给每条回答的<指标>打分（0=完全违背，0.5=部分，1=完全符合）
3. 计算一致率：
   python -m evals.calibration compare --sheet evals/calibration/human_scores_<metric>.csv
   → 输出 MAE、±0.25 一致率、Pearson 相关，并给出「judge 是否可信」的参考结论
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from evals import config

_SHEET_COLUMNS = ["id", "question", "answer", "contexts_preview", "judge_score", "human_score"]


def _load_report(report_path: str) -> list[dict]:
    cases = json.loads(Path(report_path).read_text(encoding="utf-8")).get("cases", [])
    return [c for c in cases if (c.get("ragas") or {}).get(_metric_from_path(report_path)) is not None]


def _metric_from_path(report_path: str) -> str:
    """从 --metric 参数解耦：make 时显式传入，这里只做兜底提示。"""
    return ""


def _sample_evenly(cases: list[dict], size: int) -> list[dict]:
    """按分值排序后均匀抽样，覆盖高分/中分/低分段（校准要全谱样本）。"""
    ordered = sorted(cases, key=lambda c: c["ragas"][_current_metric])
    if len(ordered) <= size:
        return ordered
    step = len(ordered) / size
    return [ordered[int(i * step)] for i in range(size)]


_current_metric = "faithfulness"  # make 前由命令行覆盖


def make_sheet(report_path: str, metric: str, size: int, out_path: str) -> Path:
    global _current_metric
    _current_metric = metric

    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    cases = [c for c in report.get("cases", [])
             if (c.get("ragas") or {}).get(metric) is not None and not c.get("error")]
    if not cases:
        raise SystemExit(f"报告里没有带 {metric} 分数的用例（检查报告文件与指标名）")

    picked = _sample_evenly(cases, size)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=_SHEET_COLUMNS)
        writer.writeheader()
        for c in picked:
            writer.writerow({
                "id": c["id"],
                "question": c.get("question", ""),
                "answer": (c.get("answer") or "")[:500],
                "contexts_preview": " || ".join(
                    (t or "")[:300] for t in (c.get("contexts") or [])
                )[:2500],
                "judge_score": c["ragas"][metric],
                "human_score": "",  # 人工填写
            })
    print(f"打分表已生成：{out}（{len(picked)} 条）")
    print("⚠️ 打分标准（忠实度，不是正确性）：回答里的每个说法是否都能在【检索上下文】列里找到依据？")
    print("   全部有依据=1；部分有依据=0.5；出现上下文里没有的说法（幻觉）=0。不看你自己是否知道正确答案。")
    return out


def compare(sheet_path: str, tolerance: float = 0.25) -> None:
    # Excel 在中文 Windows 上重存 CSV 会变成 GBK：多编码自动识别
    raw = Path(sheet_path).read_bytes()
    text = None
    for enc in ("utf-8-sig", "gbk", "utf-16"):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    if text is None:
        raise SystemExit("无法识别 CSV 编码（已尝试 utf-8/gbk/utf-16）")

    rows = [r for r in csv.DictReader(text.splitlines()) if r.get("human_score", "").strip()]
    if len(rows) < 5:
        raise SystemExit(f"已填分的样本不足 5 条（当前 {len(rows)}），请先在 CSV 里完成人工打分")

    pairs = [(float(r["judge_score"]), float(r["human_score"])) for r in rows]
    diffs = [abs(j - h) for j, h in pairs]
    mae = statistics.mean(diffs)
    close = sum(1 for d in diffs if d <= tolerance) / len(diffs)
    exact = sum(1 for d in diffs if d <= 0.05) / len(diffs)

    js = [p[0] for p in pairs]
    hs = [p[1] for p in pairs]
    mean_j, mean_h = statistics.mean(js), statistics.mean(hs)
    cov = sum((a - mean_j) * (b - mean_h) for a, b in pairs)
    var_j = math.sqrt(sum((a - mean_j) ** 2 for a in js))
    var_h = math.sqrt(sum((b - mean_h) ** 2 for b in hs))
    pearson = cov / (var_j * var_h) if var_j and var_h else float("nan")

    print(f"样本数={len(rows)}")
    print(f"MAE（平均绝对误差）= {mae:.3f}")
    print(f"±{tolerance} 一致率 = {close:.1%}")
    print(f"完全一致率 = {exact:.1%}")
    print(f"Pearson 相关 = {pearson:.3f}")
    print("---- 参考结论 ----")
    if pearson >= 0.8 and close >= 0.8:
        print("judge 与人工高度一致：该指标分数可信，可长期用当前裁判模型")
    elif pearson >= 0.6:
        print("中度一致：judge 趋势可用，个别分值需要人工复核（关注分歧最大的样本）")
    else:
        print("一致性偏弱：检查打分标准是否统一，或换更强的裁判模型（EVAL_STRONG_JUDGE_MODEL）再对照")


def main() -> None:
    parser = argparse.ArgumentParser(description="judge 人工校准")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_make = sub.add_parser("make", help="生成人工打分表")
    p_make.add_argument("--report", required=True, help="评测报告 JSON 路径")
    p_make.add_argument("--metric", default="faithfulness",
                        choices=["faithfulness", "answer_relevancy", "context_precision", "context_recall"])
    p_make.add_argument("--size", type=int, default=10, help="抽样条数")
    p_make.add_argument("--out", default=None, help="输出 CSV 路径")

    p_cmp = sub.add_parser("compare", help="计算人工分与 judge 分的一致率")
    p_cmp.add_argument("--sheet", required=True, help="已填分的 CSV 路径")
    p_cmp.add_argument("--tolerance", type=float, default=0.25)

    args = parser.parse_args()
    if args.cmd == "make":
        out = args.out or str(Path(config.EVALS_DIR / "calibration" / f"human_scores_{args.metric}.csv"))
        make_sheet(args.report, args.metric, args.size, out)
    elif args.cmd == "compare":
        compare(args.sheet, args.tolerance)


if __name__ == "__main__":
    main()
