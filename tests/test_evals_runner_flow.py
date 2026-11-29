"""runner + report 全流程干跑测试：mock 管道、skip_ragas，不连 Milvus、不调 LLM。"""
import json
import pathlib

import pytest

from evals import config, runner

CASE = {
    "id": "gm-000-test",
    "question": "测试问题？",
    "ground_truth": "测试标准答案。",
    "gold_chunks": ["红表笔插入正极V端口"],
    "source_doc": "测试文档",
    "tags": ["normal"],
}

FAKE_PIPE = {
    "answer": "红表笔插入正极V端口，黑表笔插入COM端口。",
    "contexts": ["说明：红表笔插入正极V端口，黑色表笔插入负极COM端口。", "无关chunk"],
    "reranked_docs": [],
    "rrf_chunks": [],
    "item_names": ["RS-12 数字万用表"],
    "rewritten_query": "RS-12 数字万用表测试问题",
    "task_id": "eval-test",
}


def test_run_evaluation_dry_flow(tmp_path, monkeypatch):
    # mock 管道：不连 Milvus / 不调 LLM
    monkeypatch.setattr(runner, "run_pipeline_case", lambda case, **kw: dict(FAKE_PIPE))
    # 报告写到临时目录
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)

    gs = tmp_path / "golden_set_test.json"
    gs.write_text(json.dumps([CASE], ensure_ascii=False), encoding="utf-8")

    result = runner.run_evaluation(str(gs), skip_ragas=True)

    # 检索层指标来自 gold_chunks 子串命中
    assert result["cases"][0]["retrieval"]["hit_rate"] == 1.0
    assert result["cases"][0]["retrieval"]["recall_at_k"] == 1.0
    # skip_ragas：生成层不出现
    assert result["meta"]["skip_ragas"] is True
    assert not any(k.startswith("ragas_") for k in result["summary"])
    # 报告双产物落盘
    assert result["files"]  # write_report 路径已并入返回结构


def test_only_ids_filter(tmp_path, monkeypatch):
    def fake_pipe(case, **kw):
        return {**FAKE_PIPE, "contexts": [f"{case.id} 的 gold 命中文本"]}

    monkeypatch.setattr(runner, "run_pipeline_case", fake_pipe)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    cases = [
        dict(CASE, id="a-1", gold_chunks=["a-1 的 gold"]),
        dict(CASE, id="b-1", gold_chunks=["b-1 的 gold"]),
    ]
    gs = tmp_path / "gs.json"
    gs.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

    result = runner.run_evaluation(str(gs), skip_ragas=True, only_ids=["b-1"])
    assert [c["id"] for c in result["cases"]] == ["b-1"]
    assert result["meta"]["only_ids"] == ["b-1"]

    with pytest.raises(ValueError):
        runner.run_evaluation(str(gs), skip_ragas=True, only_ids=["不存在的id"])


def test_merge_with_previous(tmp_path, monkeypatch):
    def fake_pipe(case, **kw):
        return {**FAKE_PIPE, "contexts": [f"{case.id} 的 gold 命中文本"]}

    monkeypatch.setattr(runner, "run_pipeline_case", fake_pipe)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    cases = [
        dict(CASE, id="a-1", gold_chunks=["a-1 的 gold"]),
        dict(CASE, id="b-1", gold_chunks=["b-1 的 gold"]),
    ]
    gs = tmp_path / "gs.json"
    gs.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

    full = runner.run_evaluation(str(gs), skip_ragas=True)
    assert len(full["cases"]) == 2

    # 篡改历史报告里 a-1 的得分，模拟「旧结果过期，只重跑 a-1」
    prev_json = pathlib.Path(full["files"]["json"])
    prev = json.loads(prev_json.read_text(encoding="utf-8"))
    prev["cases"][0]["retrieval"]["recall_at_k"] = 0.0
    prev_json.write_text(json.dumps(prev, ensure_ascii=False), encoding="utf-8")

    merged = runner.run_evaluation(
        str(gs), skip_ragas=True, only_ids=["a-1"], merge_with=full["files"]["json"]
    )
    assert len(merged["cases"]) == 2  # 合并后仍是全量视图
    by_id = {c["id"]: c for c in merged["cases"]}
    assert by_id["a-1"]["retrieval"]["recall_at_k"] == 1.0  # 新结果覆盖旧结果
    assert by_id["b-1"]["retrieval"]["recall_at_k"] == 1.0  # 历史结果保留
    assert merged["meta"]["merged_from"] == full["files"]["json"]
    assert merged["summary"]["recall_at_k"] == 1.0  # 汇总按合并后重算
