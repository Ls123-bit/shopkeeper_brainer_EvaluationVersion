"""查询管道评测适配器（进程内直调，不起 8001 服务）。

评测专用约定（全部无侵入：monkeypatch 运行时生效，不改主工程代码）：
- 屏蔽 Mongo 历史写入：AnswerOutPutNode.save_history 置为 no-op，评测不污染会话存储；
- web 搜索分支默认关闭（config.EVAL_WEB_SEARCH_ENABLED=false）：WebMcpSearchNode.process
  置为原样返回 state——联网结果不可复现且污染检索归因；
- 超时保护：单条用例 invoke 超时（EVAL_CASE_TIMEOUT_S，默认 240s），超时抛
  TimeoutError 由 runner 记为该题失败，不拖垮整批。
"""
from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any
from unittest import mock

from evals import config
from evals.business_metrics import classify_gate_action
from evals.schema import EvalCase

_DEFAULT_CASE_TIMEOUT_S = float(os.getenv("EVAL_CASE_TIMEOUT_S", "240"))


def _run_with_timeout(fn, arg: Any, timeout: float) -> Any:
    """在单线程执行器中运行 fn(arg)，超时立即抛 TimeoutError 且不阻塞等待卡死线程。"""
    pool = ThreadPoolExecutor(max_workers=1)
    timed_out = False
    try:
        future = pool.submit(fn, arg)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            timed_out = True
            future.cancel()
            raise
    finally:
        pool.shutdown(wait=not timed_out, cancel_futures=True)


def run_pipeline_case(
    case: EvalCase,
    web_search: bool | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """对单条用例跑完整查询管道，返回评测所需产物与中间态。

    Args:
        case: 评测用例。
        web_search: 是否启用 web 搜索分支；None 时读 config.EVAL_WEB_SEARCH_ENABLED。
        timeout_s: 单条用例超时秒数；None 时读 EVAL_CASE_TIMEOUT_S。

    Returns:
        {answer, contexts, reranked_docs, rrf_chunks, item_names, rewritten_query, gate_action, task_id}
        - contexts：reranked_docs 的 content 列表（ragas 指标的 retrieved_contexts）；
        - reranked_docs / rrf_chunks：保留完整结构，供检索层指标与调试。
    """
    # 延迟导入：--help / 纯检索指标单测场景不必装载全图
    from knowledge.processor.query_processor.main_graph import query_app
    from knowledge.processor.query_processor.state import create_default_state

    use_web = config.EVAL_WEB_SEARCH_ENABLED if web_search is None else web_search
    timeout = timeout_s if timeout_s is not None else _DEFAULT_CASE_TIMEOUT_S

    task_id = f"eval-{case.id}-{uuid.uuid4().hex[:8]}"
    state = create_default_state(
        original_query=case.question,
        session_id=f"eval-{case.id}",
        task_id=task_id,
        is_stream=False,  # 评测恒为非流式：直接拿完整 answer
    )

    with _eval_sandbox(use_web_search=use_web):
        result = _run_with_timeout(query_app.invoke, state, timeout)

    reranked_docs = result.get("reranked_docs") or []
    item_names = result.get("item_names") or []
    answer = result.get("answer", "")
    return {
        "answer": answer,
        "contexts": [d.get("content", "") for d in reranked_docs if d.get("content")],
        "reranked_docs": reranked_docs,
        "rrf_chunks": result.get("rrf_chunks") or [],
        "item_names": item_names,
        "rewritten_query": result.get("rewritten_query", ""),
        "gate_action": classify_gate_action(item_names, answer),
        "task_id": task_id,
    }


def run_gate_only_case(
    case: EvalCase,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """只跑前置商品名消歧门控节点（ItemNameConfirmedNode），不触发下游检索与生成。

    用于 --gate-only 极速评测商品消歧准确率 / 误拦截率 / 误放行率（15 题约 15 秒）。
    屏蔽历史会话读取，保证单轮评测结果确定且不依赖 MongoDB 会话数据。
    """
    from knowledge.processor.query_processor.nodes import item_name_confirmed_node as gate_mod
    from knowledge.processor.query_processor.state import create_default_state

    timeout = timeout_s if timeout_s is not None else _DEFAULT_CASE_TIMEOUT_S
    task_id = f"eval-gate-{case.id}-{uuid.uuid4().hex[:8]}"
    state = create_default_state(
        original_query=case.question,
        session_id=f"eval-gate-{case.id}",
        task_id=task_id,
        is_stream=False,
    )

    node = gate_mod.ItemNameConfirmedNode()
    with mock.patch.object(gate_mod, "get_recent_messages", lambda **kw: []):
        result = _run_with_timeout(node.process, state, timeout)

    item_names = result.get("item_names") or []
    answer = result.get("answer", "")
    return {
        "answer": answer,
        "contexts": [],
        "reranked_docs": [],
        "rrf_chunks": [],
        "item_names": item_names,
        "rewritten_query": result.get("rewritten_query", ""),
        "gate_action": classify_gate_action(item_names, answer),
        "task_id": task_id,
    }


@contextmanager
def _eval_sandbox(use_web_search: bool):
    """运行时补丁上下文：仅做无副作用隔离（关 web 搜索 + 屏蔽历史落库）。

    注：主工程三个并行检索节点（HybridVectorSearch / HyDeVectorSearchNode /
    WebMcpSearchNode）的错误/空结果路径均已规范为 return {}，不再需要沙箱护栏，
    以保证评测行为与生产主图完全一致。
    """
    from knowledge.processor.query_processor.nodes.answer_output_node import AnswerOutPutNode
    from knowledge.processor.query_processor.nodes.web_mcp_search_node import WebMcpSearchNode

    patches = []

    if not use_web_search:
        # 评测关 web：不建 MCP 连接、无状态更新（{} 是 langgraph 的「无更新」语义）
        patches.append(mock.patch.object(WebMcpSearchNode, "process", lambda self, state: {}))
    # 评测恒屏蔽历史写入：不污染生产 MongoDB
    patches.append(mock.patch.object(AnswerOutPutNode, "save_history", lambda self, state: None))
    for p in patches:
        p.start()
    try:
        yield
    finally:
        for p in patches:
            p.stop()
