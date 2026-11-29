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
    assert merged["meta"]["n_cases"] == 2
    assert merged["meta"]["n_ran"] == 1
    assert merged["summary"]["recall_at_k"] == 1.0  # 汇总按合并后重算


def test_by_tag_summary_and_refusal_accuracy(tmp_path, monkeypatch):
    """验证按 tags 分桶汇总、unanswerable 独立拒答准确率，以及单事件循环复用。"""
    import asyncio
    from evals import ragas_metrics

    answers = {
        "n-1": "黑色表笔插 COM 端口，红色表笔插 V 端口。",
        "u-1": "根据提供的参考内容，未提及该产品的防水等级信息。",
        "u-2": "该产品防水等级为 IP68。",  # 未拒答（幻觉）
    }

    def fake_pipe(case, **kw):
        return {
            **FAKE_PIPE,
            "answer": answers[case.id],
            "contexts": [f"{case.id} 的 gold 命中文本"],
        }

    seen_loops = []
    closed = {"flag": False}

    def fake_build_metrics(provider=None, strong=False):
        return {"dummy": object()}

    async def fake_ascore_case(metrics, *, question, answer, contexts, ground_truth):
        seen_loops.append(asyncio.get_running_loop())
        is_refusal = "未提及" in answer
        return {
            "faithfulness": 1.0,
            "answer_relevancy": 0.0 if is_refusal else 0.9,
            "context_precision": 1.0,
            "context_recall": 1.0,
        }

    async def fake_aclose_metrics(metrics):
        closed["flag"] = True

    monkeypatch.setattr(runner, "run_pipeline_case", fake_pipe)
    monkeypatch.setattr(ragas_metrics, "build_metrics", fake_build_metrics)
    monkeypatch.setattr(ragas_metrics, "ascore_case", fake_ascore_case)
    monkeypatch.setattr(ragas_metrics, "aclose_metrics", fake_aclose_metrics)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)

    cases = [
        dict(CASE, id="n-1", gold_chunks=["n-1 的 gold"], tags=["normal"]),
        dict(CASE, id="u-1", gold_chunks=[], tags=["unanswerable"]),
        dict(CASE, id="u-2", gold_chunks=[], tags=["unanswerable"]),
    ]
    gs = tmp_path / "gs_tags.json"
    gs.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

    result = runner.run_evaluation(str(gs), skip_ragas=False)

    # 所有用例共用同一个事件循环且退出时关闭底层客户端
    assert len(seen_loops) == 3
    assert len({id(lp) for lp in seen_loops}) == 1
    assert closed["flag"] is True

    # 拒答准确率：u-1 正确拒答(1.0) + u-2 编造(0.0) => 0.5
    summary = result["summary"]
    assert summary["refusal_accuracy"] == 0.5
    assert summary["answerable_ragas_answer_relevancy"] == 0.9
    assert summary["by_tag"]["normal"]["count"] == 1
    assert summary["by_tag"]["unanswerable"]["count"] == 2
    assert summary["by_tag"]["unanswerable"]["refusal_accuracy"] == 0.5

    # Markdown 报告包含分桶表与拒答准确率
    md_text = pathlib.Path(result["files"]["markdown"]).read_text(encoding="utf-8")
    assert "按标签分桶汇总（By Tag）" in md_text
    assert "拒答准确率" in md_text


def test_pipeline_adapter_timeout_does_not_block(monkeypatch):
    """验证单题超时会立即抛出 TimeoutError，不会在退出线程池时阻塞等待卡死线程。"""
    import time
    from contextlib import contextmanager
    from evals import pipeline_adapter
    from evals.schema import EvalCase
    from knowledge.processor.query_processor import main_graph

    def slow_invoke(state):
        time.sleep(2.0)
        return {"answer": "too late", "reranked_docs": []}

    @contextmanager
    def noop_sandbox(use_web_search):
        yield

    monkeypatch.setattr(main_graph.query_app, "invoke", slow_invoke)
    monkeypatch.setattr(pipeline_adapter, "_eval_sandbox", noop_sandbox)

    case = EvalCase.model_validate(CASE)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        pipeline_adapter.run_pipeline_case(case, timeout_s=0.1)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"超时后发生线程阻塞，实际耗时 {elapsed:.2f}s"
