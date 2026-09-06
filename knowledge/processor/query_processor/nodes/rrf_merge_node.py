from typing import Tuple, List, Dict, Any
from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState


class RrfMergeNode(BaseNode):

    name = "rrf_merge_node"
    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1. 获取本地检索的两路结果
        embedding_chunks = state.get('embedding_chunks') or []
        hyde_embedding_chunks = state.get('hyde_embedding_chunks') or []

        # 2. 定义两路检索结果和对应路的权重映射表（等权：测试 后续获取到一批query之后再进行观察调整，但是不必过多纠结，因为rrf计算得分中影响因子最大的是并不是weight这个系数，而是k）
        search_result_weight = {
            "embedding_search_chunks": (self._validate_search_result(embedding_chunks), 1.0),
            "hyde_embedding_search_chunks": (self._validate_search_result(hyde_embedding_chunks), 1.0),
        }

        # 3. 收集映射表中的搜索结果和权重
        rrf_inputs = list(search_result_weight.values())

        # 4. 利用RRF计算两路文档的分数（去重、排序不用管）
        merged_rrf_results = self._merge_rrf_docs(rrf_inputs,
                                                  self.config.rrf_k,
                                                  self.config.rrf_max_results)

        # 4. 1 获取对象  迭代得到元组 只取元组的第一个元素（字典）第二个元素不要
        merged_rrf = [rrf_res for rrf_res, _ in merged_rrf_results]

        # 5. 更新state
        state['rrf_chunks'] = merged_rrf

        # 6. 返回
        return state

    def _merge_rrf_docs(self, rrf_inputs: List[Tuple[List[Dict[str, Any]], float]], rrf_k: int, rrf_max_results: int) -> \
            List[Tuple[Dict[str, Any], float]]:
        """
        RRF计算多路检索返回的文档得分
        公式：weight(i)/ k+rank(i)[doc]
        Args:
            rrf_inputs:  多路检索的文档以及对应的权重
            rrf_k:  平滑参数
            rrf_max_results: 最大返回的个数

        Returns:
           多路检索文档对象以及经过RRF计算之后的文档得分
           Tuple[Dict,Float]:第一个元素是文档对象 第二个元素是文档对象对应的得分

        """

        chunk_score = {}
        chunk_data = {}  # chunk_id 和chunk对象

        # 1. 遍历所有路的检索结果  和对应的权重
        for search_result, weight in rrf_inputs:

            # 2. 遍历某一路的检索结果   （遍历每一路结果里面的每一个文档  算得分 还要其排名  索引从一开始（排名））
            for rank, entity in enumerate(search_result, 1):

                # 2.1 获取chunk_id
                chunk_id = entity.get('chunk_id')

                # 2.2 判断chunk_id   如果不含有chunk_id就不要这个chunk了
                if not chunk_id:
                    continue

                # 2.3 存储chunk_id的分数        根据chunk_id这个k去找分数 如果没有这个k 默认为 0
                chunk_score[chunk_id] = chunk_score.get(chunk_id, float(0)) + weight / (rrf_k + rank)

                # 2.4 存储chunk_id 和chunk对象
                chunk_data.setdefault(chunk_id, entity)  # （默认根据key）去重   setdefault是去重的api  如果有这个k什么都不干 如果没有 将kv丢进去
#上面得到了rrf的中间输出 还要做排序
        # 3. 排序以及构建chunk对象和得分的结果   （排序第一个参数要用一个可迭代对象） 元组里面是文档片段内容 ？和匹配分数
        final_rrf_result = sorted([(chunk_data.get(chunk_id), score) for chunk_id, score in chunk_score.items()],
                                  key=lambda x: x[1], reverse=True)#x[1]根据前面元组的 score进行排序 并且降序排序

        # 4. 返回(简单使用rrf_max_results判断 返回)   如果有rrf_max_results返回final_rrf_result[:rrf_max_results] 否则全返回final_rrf_result
        return final_rrf_result[:rrf_max_results] if rrf_max_results else final_rrf_result

    def _validate_search_result(self, search_result: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        校验多路检索的结果
        Args:
            search_result:

        Returns:
            字典列表[字典对象中只有entity字段的内容]
        """

        # 1. 判断是否为空
        if not search_result:
            return []

        # 2. 遍历字典对象
        search_results = []
        for res in search_result:

            # 2.1 判断对象是否存在以及对应类型是否预期
            if not res or not isinstance(res, dict):
                continue

            # 2.2 获取 entity对象
            entity = res.get('entity')

            # 2.3 判断对象是否存在以及对应类型是否预期
            if not entity or not isinstance(entity, dict):
                continue

            search_results.append(entity)

        return search_results


if __name__ == "__main__":
    print("=" * 60)
    print("开始测试: RRF 融合节点")
    print("=" * 60)

    # 模拟两路检索结果
    # chunk_1 命中 2 路（预期最高分）
    # chunk_2 命中 2 路
    # chunk_3, chunk_4 各命中 1 路
    mock_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#3"}},
        ],
    }

    print("【输入状态】:")
    print(f"  embedding_chunks: {len(mock_state['embedding_chunks'])} 条")
    print(f"  hyde_embedding_chunks: {len(mock_state['hyde_embedding_chunks'])} 条")
    print("-" * 60)

    rrf_node = RrfMergeNode()
    result = rrf_node.process(mock_state)
