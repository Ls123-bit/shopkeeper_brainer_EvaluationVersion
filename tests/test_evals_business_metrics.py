"""evals.business_metrics 与 --gate-only 端到端单测（零外部依赖）。"""
from __future__ import annotations

import json
import pathlib

from evals import config, runner
from evals.business_metrics import (
    classify_gate_action,
    compute_gate_metrics,
    compute_image_metrics,
    extract_image_urls,
)
from evals.schema import EvalCase


def test_extract_and_ground_minio_url_with_spaces():
    url = "http://MINIO_HOST:9000/knowledge-base-v1/H3C LA2608室内无线网关 用户手册/abc.jpg"
    answer = f"通过 3G/4G 连接。\n\n【图片】\n<{url}>"
    contexts = [f"![示意图]({url})"]

    urls, empty = extract_image_urls(answer)
    assert urls == [url]
    assert empty is False

    m = compute_image_metrics(answer, contexts)
    assert m["n_images"] == 1
    assert m["n_grounded_images"] == 1
    assert m["image_grounding_rate"] == 1.0
    assert m["has_image_hallucination"] == 0.0
    assert m["empty_image_block"] == 0.0


def test_detect_hallucinated_image_url_and_ignore_non_image_links():
    answer = (
        "请访问官网 http://www.95105369.com/Web/Manuals.aspx 查看手册。\n\n"
        "【图片】\n"
        "<https://example.com/rs_pro_rs12_battery_cover.jpg>"
    )
    contexts = ["官网 http://www.95105369.com/Web/Manuals.aspx，不含任何图片"]

    m = compute_image_metrics(answer, contexts)
    assert m["n_images"] == 1
    assert m["n_grounded_images"] == 0
    assert m["hallucinated_urls"] == ["https://example.com/rs_pro_rs12_battery_cover.jpg"]
    assert m["image_grounding_rate"] == 0.0
    assert m["has_image_hallucination"] == 1.0


def test_detect_empty_image_block():
    answer = "适用温度范围为 0℃ ~ 35℃。\n\n【图片】\n"
    m = compute_image_metrics(answer, ["操作环境 0~35℃"])
    assert m["n_images"] == 0
    assert m["image_grounding_rate"] is None
    assert m["has_image_hallucination"] == 0.0
    assert m["empty_image_block"] == 1.0


def test_classify_and_compute_gate_metrics():
    assert classify_gate_action(["RS PRO RS-12 数字万用表"], "") == "pass"
    assert classify_gate_action([], "我不确定您指的是哪款产品。您是在询问以下产品吗：H3C LA2608？") == "clarify"
    assert classify_gate_action([], "抱歉，我无法识别您询问的具体产品名称，请提供更准确的产品名称或型号。") == "reject"

    # 期望 pass，实际 clarify => 误拦截
    g_fb = compute_gate_metrics("clarify", [], "pass", ["LA2608"])
    assert g_fb["gate_correct"] == 0.0
    assert g_fb["false_block"] == 1.0
    assert g_fb["false_pass"] is None
    assert g_fb["item_match"] == 0.0

    # 期望 reject，实际 pass => 误放行
    g_fp = compute_gate_metrics("pass", ["RS-12"], "reject", [])
    assert g_fp["gate_correct"] == 0.0
    assert g_fp["false_block"] is None
    assert g_fp["false_pass"] == 1.0

    # 期望 pass，实际 pass 且商品名子串命中
    g_ok = compute_gate_metrics("pass", ["RS PRO RS-12 数字万用表"], "pass", ["RS-12"])
    assert g_ok["gate_correct"] == 1.0
    assert g_ok["false_block"] == 0.0
    assert g_ok["item_match"] == 1.0


def test_disambiguation_v1_schema_valid():
    path = config.GOLDEN_SET_DIR / "disambiguation_v1.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw]
    assert len(cases) == 15
    assert len({c.id for c in cases}) == 15
    gates = {c.expected_gate for c in cases}
    assert gates == {"pass", "clarify", "reject"}


def test_runner_gate_only_flow(tmp_path, monkeypatch):
    fake_outputs = {
        "d-pass": {
            "answer": "",
            "contexts": [],
            "item_names": ["RS PRO RS-12 数字万用表"],
            "rewritten_query": "RS-12 测电压",
            "gate_action": "pass",
            "task_id": "t1",
        },
        "d-fb": {
            "answer": "我不确定您指的是哪款产品。您是在询问以下产品吗：H3C LA2608？",
            "contexts": [],
            "item_names": [],
            "rewritten_query": "",
            "gate_action": "clarify",
            "task_id": "t2",
        },
        "d-rej": {
            "answer": "抱歉，我无法识别您询问的具体产品名称，请提供更准确的产品名称或型号。",
            "contexts": [],
            "item_names": [],
            "rewritten_query": "",
            "gate_action": "reject",
            "task_id": "t3",
        },
    }

    monkeypatch.setattr(runner, "run_gate_only_case", lambda case, **kw: fake_outputs[case.id])
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)

    cases = [
        {"id": "d-pass", "question": "RS12 测电压", "tags": ["short_name"], "expected_gate": "pass", "expected_items": ["RS-12"]},
        {"id": "d-fb", "question": "H3C LA2608 连网", "tags": ["short_name"], "expected_gate": "pass", "expected_items": ["LA2608"]},
        {"id": "d-rej", "question": "小米路由器重置", "tags": ["out_of_catalog"], "expected_gate": "reject", "expected_items": []},
    ]
    gs = tmp_path / "dis_test.json"
    gs.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

    result = runner.run_evaluation(str(gs), gate_only=True)
    summary = result["summary"]
    assert result["meta"]["gate_only"] is True
    assert result["meta"]["skip_ragas"] is True
    assert abs(summary["gate_accuracy"] - 2 / 3) < 1e-9
    assert summary["false_block_rate"] == 0.5
    assert summary["false_pass_rate"] == 0.0
    assert summary["item_match_rate"] == 0.5
    assert "image_hallucination_rate" not in summary  # gate-only 不评图片

    md_text = pathlib.Path(result["files"]["markdown"]).read_text(encoding="utf-8")
    assert "商品消歧门控专项" in md_text
    assert "误拦截率" in md_text
    assert "short_name" in md_text
