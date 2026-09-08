"""查询流程状态类型定义

定义完整的查询状态结构和辅助函数。
"""

from typing import TypedDict, List
import copy


class QueryGraphState(TypedDict):
    """
    Represents the state of our query graph.
    Attributes:
    各个属性的结构
    """
    session_id: str # 会话ID  会话id和任务id都是在与前端对接的时候用到   会话id是在纯历史会话的时候用到的
    task_id:str # 任务ID

    message_id: str # 消息ID  也和历史对话有关

    original_query: str # 原始查询
    embedding_chunks: list # 已向量化的切片   普通检索的时候用得到
    hyde_embedding_chunks: list # 已向量化的假设性问题切片  hyde召回的时候用到
    rrf_chunks: list # rrf排序后的切片
    web_search_docs: list # 搜索结果
    reranked_docs: list  # 排序后的文档
    prompt: str  #提示词
    answer: str #答案
    item_names: List[str] # 商品名称  导入时提取商品名 查询时 确认商品名
    rewritten_query: str  #重写答案   调用LLM 因为用户的原始查询往往口语化、带噪音，直接拿去做向量检索效果不好。LLM 改写的核心目的是**提升下游检索的召回质量**。
    history: list   # 历史对话
    is_stream: bool # 是否流式输出  控制流式还是非流式 不是流式直接推 如果是流式 通过sse去推


# ==================== 默认状态 ====================

DEFAULT_STATE: QueryGraphState = {
    "session_id": "",               # 会话ID
    "task_id": "",               # 任务ID
    "message_id": "",               # 消息ID
    "original_query": "",           # 原始查询
    "embedding_chunks": [],         # 已向量化的切片
    "hyde_embedding_chunks": [],    # 已向量化的假设性问题切片
    "rrf_chunks": [],               # rrf排序后的切片
    "web_search_docs": [],          # 搜索结果
    "reranked_docs": [],            # 排序后的文档
    "prompts": "",                   # 提示词
    "answer": "",                   # 答案
    "item_names": [],               # 商品名称
    "rewritten_query": "",          # 重写查询
    "history": [],                  # 历史对话
    "is_stream": False,             # 是否流式输出 (默认设为 False)
}

def create_default_state(**overrides) -> QueryGraphState:
    """创建默认状态，支持字段覆盖。

    Args:
        **overrides: 要覆盖的字段键值对。

    Returns:
        新的状态实例，包含默认值和覆盖值。

    """
    state = copy.deepcopy(DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> QueryGraphState:
    """获取默认状态副本。

    Returns:
        状态副本，避免修改全局默认值。
    """
    return copy.deepcopy(DEFAULT_STATE)


graph_default_state = DEFAULT_STATE
