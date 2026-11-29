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
from evals.schema import EvalCase

_DEFAULT_CASE_TIMEOUT_S = float(os.getenv("EVAL_CASE_TIMEOUT_S", "240"))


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
        {answer, contexts, reranked_docs, rrf_chunks, item_names, rewritten_query, task_id}
        - contexts：reranked_docs 的 content 列表（ragas 指标的 retrieved_contexts）；
        - reranked_docs / rrf_chunks：保留完整结构，供检索层指标与调试。
    """
    # 延迟导入：--help / 纯检索指标单测场景不必装载全图
    from knowledge.processor.query_processor.main_graph import query_app
    from knowledge.processor.query_processor.state import create_default_state
    from knowledge.processor.query_processor.nodes.answer_output_node import AnswerOutPutNode
    from knowledge.processor.query_processor.nodes.web_mcp_search_node import WebMcpSearchNode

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
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(query_app.invoke, state)
            result = future.result(timeout=timeout)

    reranked_docs = result.get("reranked_docs") or []
    return {
        "answer": result.get("answer", ""),
        "contexts": [d.get("content", "") for d in reranked_docs if d.get("content")],
        "reranked_docs": reranked_docs,
        "rrf_chunks": result.get("rrf_chunks") or [],
        "item_names": result.get("item_names") or [],
        "rewritten_query": result.get("rewritten_query", ""),
        "task_id": task_id,
    }


@contextmanager
def _eval_sandbox(use_web_search: bool):
    """运行时补丁上下文：关 web 搜索 + 屏蔽历史落库 + 并行写冲突护栏。

    隐患背景：主工程三个并行检索节点的错误/空结果路径 `return state`（完整状态
    字典），会与其他两路的精确更新（如 {"embedding_chunks": [...]}) 在同一
    superstep 撞 key，触发 langgraph InvalidUpdateError。评测沙箱在不改主工程
    代码的前提下加护栏：节点若返回完整 state（=「本轮无更新」语义），转成
    LangGraph 规范的空更新 {}。
    """
    from knowledge.processor.query_processor.nodes.answer_output_node import AnswerOutPutNode
    from knowledge.processor.query_processor.nodes.hybrid_vector_search_node import HybridVectorSearch
    from knowledge.processor.query_processor.nodes.hyde_vector_search_node import HyDeVectorSearchNode
    from knowledge.processor.query_processor.nodes.web_mcp_search_node import WebMcpSearchNode

    patches = []

    if not use_web_search:
        # 评测关 web：不建 MCP 连接、无状态更新（{} 是 langgraph 的「无更新」语义）
        patches.append(mock.patch.object(WebMcpSearchNode, "process", lambda self, state: {}))
    else:
        patches.append(mock.patch.object(
            WebMcpSearchNode, "process", _full_state_to_empty(WebMcpSearchNode)))
    # 混合检索 / HyDe 的错误路径会 return state，同样需要护栏
    patches.append(mock.patch.object(
        HybridVectorSearch, "process", _full_state_to_empty(HybridVectorSearch)))
    patches.append(mock.patch.object(
        HyDeVectorSearchNode, "process", _full_state_to_empty(HyDeVectorSearchNode)))
    # 评测恒屏蔽历史写入：不污染生产 MongoDB
    patches.append(mock.patch.object(AnswerOutPutNode, "save_history", lambda self, state: None))
    for p in patches:
        p.start()
    try:
        yield
    finally:
        for p in patches:
            p.stop()


def _full_state_to_empty(node_cls: type):
    """包装节点 process：返回完整 state（等价「无更新」）时转成空更新 {}。

    并行节点在同一 superstep 各自返回完整 state 会撞 key（InvalidUpdateError）；
    精确更新（如 {"embedding_chunks": [...]}）原样放行。
    """
    import functools

    original = node_cls.process

    @functools.wraps(original)
    def wrapper(self, state):
        result = original(self, state)
        if isinstance(result, dict) and set(result.keys()) >= set(state.keys()):
            return {}  # 完整 state 返回 = 无更新
        return result

    return wrapper
