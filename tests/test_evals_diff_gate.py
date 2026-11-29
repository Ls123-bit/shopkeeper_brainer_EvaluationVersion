"""evals.diff_gate 与 runner --baseline/--gate 单测（零外部依赖）。"""
from __future__ import annotations

import json
import pathlib

from evals import config, runner
from evals.diff_gate import compute_diff, evaluate_gate, render_diff_gate_markdown


def _make_report(recall: float, faith: float, img_hall: float, cases: list[dict]) -> dict:
    return {
        "meta": {"timestamp": "20261129_000000", "gate_only": False},
        "summary": {
            "recall_at_all": recall,
            "ragas_faithfulness": faith,
            "image_hallucination_rate": img_hall,
        },
        "cases": cases,
    }


def test_compute_diff_and_case_regressions():
    base = _make_report(
        recall=0.92,
        faith=0.95,
        img_hall=0.20,
        cases=[
            {
                "id": "c-1",
                "retrieval": {"recall_at_all": 1.0, "mrr": 1.0},
                "ragas": {"faithfulness": 1.0},
                "image_check": {"has_image_hallucination": 1.0},
            },
            {
                "id": "c-2",
                "retrieval": {"recall_at_all": 1.0, "mrr": 1.0},
                "ragas": {"faithfulness": 0.9},
                "image_check": {"has_image_hallucination": 0.0},
            },
        ],
    )
    cur = _make_report(
        recall=0.88,
        faith=0.95,
        img_hall=0.05,  # 逆向指标下降 => improved
        cases=[
            {
                "id": "c-1",
                "retrieval": {"recall_at_all": 1.0, "mrr": 1.0},
                "ragas": {"faithfulness": 1.0},
                "image_check": {"has_image_hallucination": 0.0},  # 消除图片幻觉 => improvement
            },
            {
                "id": "c-2",
                "retrieval": {"recall_at_all": 0.5, "mrr": 0.5},  # 退化 -0.5 => regression
                "ragas": {"faithfulness": 0.9},
                "image_check": {"has_image_hallucination": 1.0},  # 新增图片幻觉 => regression
            },
        ],
    )

    diff = compute_diff(base, cur, baseline_path="base.json")
    assert diff["metrics"]["recall_at_all"]["status"] == "regressed"
    assert diff["metrics"]["image_hallucination_rate"]["status"] == "improved"
    assert diff["metrics"]["ragas_faithfulness"]["status"] == "unchanged"

    reg_pairs = {(r["id"], r["metric"]) for r in diff["regressions"]}
    assert ("c-2", "Recall@all") in reg_pairs
    assert ("c-2", "MRR") in reg_pairs
    assert ("c-2", "图片幻觉") in reg_pairs

    imp_pairs = {(i["id"], i["metric"]) for i in diff["improvements"]}
    assert ("c-1", "图片幻觉") in imp_pairs


def test_evaluate_gate_pass_and_fail_conditions():
    base = _make_report(recall=0.92, faith=0.95, img_hall=0.05, cases=[])

    # 1. 全面达标且无超限回退 => PASS
    good_cur = _make_report(recall=0.91, faith=0.94, img_hall=0.05, cases=[])
    diff_good = compute_diff(base, good_cur)
    g_pass = evaluate_gate(good_cur, diff_good, max_drop=0.02)
    assert g_pass["passed"] is True
    assert g_pass["failures"] == []

    # 2. 触发三重失败：绝对下限、绝对上限、相对基线回退
    bad_cur = _make_report(recall=0.80, faith=0.90, img_hall=0.15, cases=[])
    diff_bad = compute_diff(base, bad_cur)
    g_fail = evaluate_gate(bad_cur, diff_bad, max_drop=0.02)
    assert g_fail["passed"] is False
    joined = "\n".join(g_fail["failures"])
    assert "绝对底线未达标" in joined
    assert "绝对上限超标" in joined
    assert "相对基线回退超限" in joined

    md = "\n".join(render_diff_gate_markdown(diff_bad, g_fail))
    assert "质量门禁结论：FAIL（阻断）" in md
    assert "Baseline Diff 回归对比" in md


def test_runner_baseline_and_gate_integration(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)

    cases = [
        {"id": "t-1", "question": "q1", "ground_truth": "a1", "gold_chunks": ["gold1"], "tags": ["normal"]},
        {"id": "t-2", "question": "q2", "ground_truth": "a2", "gold_chunks": ["gold2"], "tags": ["normal"]},
    ]
    gs = tmp_path / "gs.json"
    gs.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

    # 第一次跑作为 baseline（全部命中）
    monkeypatch.setattr(
        runner,
        "run_pipeline_case",
        lambda case, **kw: {
            "answer": "ok",
            "contexts": [f"含{case.gold_chunks[0]}的内容"],
            "item_names": ["RS-12"],
            "gate_action": "pass",
        },
    )
    base_res = runner.run_evaluation(str(gs), skip_ragas=True)
    base_json = base_res["files"]["json"]

    # 第二次跑模拟 t-2 检索退化（Recall@all 从 1.0 跌到 0.5）=> 应触发门禁失败
    monkeypatch.setattr(
        runner,
        "run_pipeline_case",
        lambda case, **kw: {
            "answer": "ok",
            "contexts": ["含gold1的内容"] if case.id == "t-1" else ["无关文本"],
            "item_names": ["RS-12"],
            "gate_action": "pass",
        },
    )
    cur_res = runner.run_evaluation(str(gs), skip_ragas=True, baseline=base_json, gate=True)

    assert cur_res["diff"]["metrics"]["recall_at_all"]["delta"] == -0.5
    assert cur_res["gate"]["passed"] is False
    assert any(r["id"] == "t-2" for r in cur_res["diff"]["regressions"])

    md_text = pathlib.Path(cur_res["files"]["markdown"]).read_text(encoding="utf-8")
    assert "质量门禁结论：FAIL（阻断）" in md_text
    assert "Baseline Diff 回归对比" in md_text
    assert "退化用例清单" in md_text
