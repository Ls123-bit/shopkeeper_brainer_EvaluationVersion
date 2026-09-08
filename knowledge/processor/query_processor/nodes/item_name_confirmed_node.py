import logging, re, json
from json import JSONDecodeError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
from typing import Dict, Tuple, List, Any
from langchain_core.messages import SystemMessage, HumanMessage
from knowledge.processor.query_processor.base import BaseNode
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.prompts.query_prompt import ITEM_NAME_USER_EXTRACT_TEMPLATE
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query
from knowledge.processor.query_processor.base import get_config
from knowledge.utils.mongo_history_util import get_recent_messages


class _ItemNameExtractor:

    def extract_item_name(self, original_query: str, history_context: str) -> Dict[str, Any]:
        """
        提取商品名
        Args:
            original_query: 用户原始查询
            history_context: 历史对话上下文

        Returns:

        """

        # 1. 定义LLM输出默认结果   商品名可能不止一个 所以要用空列表来接
        llm_result = {"item_names": [], "rewritten_query": original_query}

        # 2. 获取LLM客户端
        try:
            llm_client = AIClients.get_llm_client(response_format=True)#代表返回的是一个json格式的字符串
        except ConnectionError as e:
            logger.error(f"LLM客户端获取失败 原因:{str(e)}")
            return llm_result

        # 3. 获取商品名提取的提示词
        # 3.1 系统提示词
        item_name_system_prompt = "您是一位商品名提取专家，请从用户的问题以及历史对话中提取相关的商品名以及改写原始查询"
        # 3.2 用户提示词
        item_name_user_prompt = ITEM_NAME_USER_EXTRACT_TEMPLATE.format(
            history_text=history_context.strip() if history_context else "暂无历史上下文",
            query=original_query)

        # 4. 调用LLM
        try:
            llm_response = llm_client.invoke([
                SystemMessage(content=item_name_system_prompt),
                HumanMessage(content=item_name_user_prompt)
            ])
        except Exception as e:
            logger.error(f"LLM调用失败,原因：{str(e)}")
            return llm_result

        # 5. 获取LLM输出内容
        llm_response_content = llm_response.content

        # 6. 判断LLM的输出
        if not llm_response_content:
            return llm_result

        # 7. 清洗(判断输出内容的类型以及空格)和解析(反序列化)
        parsed_result: Dict[str, Any] = self._clean_and_parse(llm_response_content)

        # 8. 组装数据
        llm_result['item_names'] = parsed_result.get('item_names')#万一是空的也不管
        llm_result['rewritten_query'] = parsed_result.get('rewritten_query') if parsed_result.get(
            'rewritten_query') else original_query#如果有取出来 否则else原始查询

        # 9. 返回结果
        return llm_result
#清洗和解析
    def _clean_and_parse(self, llm_response_content: str) -> Dict[str, Any]:
        """
        清洗以及解析LLM的结果
        Args:
            llm_response_content: llm的输出

        Returns:

        """
        # 1. 去除json代码块围栏标记```{}``` llm模型换了或者模型底层调用的API升级（防御性编程）
        cleaned = re.sub(r"^```(?:json)?\s*", "", llm_response_content.strip())
        content = re.sub(r"\s*```$", "", cleaned)

        # 2. 解析
        try:
            # 2.1 反序列化
            llm_content_obj: Dict[str, Any] = json.loads(content)

            # 2.2 获取item_names
            raw_item_names = llm_content_obj.get('item_names')

            # 2.3 判断类型
            if not isinstance(raw_item_names, list):#如果不是一个列表
                item_names = []  #设为空列表
            else:#列表支持遍历  如果是字符串类型 并且也有值（去掉前后空格） 那么就拿出item_name 并且前后空格去掉
                item_names = [item_name.strip() for item_name in raw_item_names if
                              isinstance(item_name, str) and item_name.strip()]

            # 2.4 获取rewritten_query
            raw_rewritten_query = llm_content_obj.get('rewritten_query')
            if not isinstance(raw_rewritten_query, str):
                rewritten_query = ""
            else:
                rewritten_query = raw_rewritten_query.strip()

            # 2.5 返回
            return {#有问题 拿到的item_names和rewritten_query 都有可能是空的 在外面进行处理
                "item_names": item_names,
                "rewritten_query": rewritten_query
            }
        except JSONDecodeError as e:
            logger.error(f"llm输出结果{llm_response_content} 反序列化失败 原因:{str(e)}")
            raise JSONDecodeError(msg=e.msg,
                                  doc=e.doc,
                                  pos=e.pos)


class _ItemNameAligner:

    def __init__(self):
        self._config = get_config()

    def search_and_align(self, item_names: List[str]) -> Tuple[List[str], List[str]]:
        """
        检索向量数据库并且和向量数据库中的商品名对齐 最终返回确定的商品名列表或者模糊的商品名列表
        Args:
            item_names: LLM提起到商品名列表

        Returns:

        """

        # 1. 混合检索向量数据库
        search_result: List[Dict[str, Any]] = self._search_vector(item_names)
        if not search_result:#如果搜索到的结果为空 那么就返回两个空的列表
            return [], []
        # 2. 根据混合向量检索到结果做对齐【confirmed/options 】
        confirmed, options = self._align(search_result)

        # 3. 分数差异化过滤  当confirmed里面含有多个对象的时候 进行分数差异化过滤   参数 把我们确定的和搜索到的结果传进去
        if len(confirmed) > 1:
            confirmed = self._item_name_score_filter(confirmed, search_result)

        # 4. 返回确定的confirmed容器和options容器
        return confirmed, options

    def _search_vector(self, item_names: List[str]) -> List[Dict[str, Any]]:
        """
         对LLM提取到的所有商品名进行向量检索
        Args:
            item_names: LLM提取到商品名列表

        Returns:
          Dict[str, Any]:
          例子：{"extracted_name":"LLM提取的商品名1","matches":[{向量库中查询到的文档1},{向量库中查询到的文档2}]}
          例子：{"extracted_name":"LLM提取的商品名2","matches":[{向量库中查询到的文档1},{向量库中查询到的文档2}]}

        """
        final_search_result = []
        # 1. 获取Milvus客户端
        try:
            milvus_client = StorageClients.get_milvus_client()
        except ConnectionError as e:
            logger.error(f"Milvus客户端获取失败 原因:{str(e)}")
            return final_search_result
        # 2. 获取BGE-M3嵌入模型
        try:
            bge_m3_client = AIClients.get_bge_m3_client()
        except ConnectionError as e:
            logger.error(f"BGE-M3客户端获取失败 原因:{str(e)}")
            return final_search_result

        # 3. 商品名列表向量化(混合向量)
        try:
            hybrid_vector_result = generate_bge_m3_hybrid_vectors(model=bge_m3_client, embedding_documents=item_names)
        except Exception as e:
            logger.error(f"商品列表{item_names}生成混合向量失败 原因:{str(e)} ")
            return final_search_result

        # 4. 混合向量检索

        # 4.1 构建稠密以及稀疏向量场的ANNSearchRequest请求对象
        # 4.2 构建WeightedReranker对象
        # 4.3 milvus_client.hybrid_search()
        #上面的三个流程被封装在了milvus_utils

        for index, item_name in enumerate(item_names):#enumerate是**Python 原生内置函数**，不需要 import，作用：**遍历序列，同时拿到 下标索引 + 元素**。
            # 4.1 构建稠密以及混合向量的检索请求
            hybrid_requests = create_hybrid_search_requests(hybrid_vector_result['dense'][index],
                                                            hybrid_vector_result['sparse'][index])

            # 4.2 执行混合检索
            hybrid_search_result = execute_hybrid_search_query(milvus_client=milvus_client,
                                                               collection_name=self._config.item_name_collection,
                                                               search_requests=hybrid_requests,
                                                               ranker_weights=(0.5, 0.5),
                                                               norm_score=True,
                                                               limit=5,
                                                               output_fields=['item_name']
                                                               )

            # 4.3 解析结果

            matches = [{"score": item_search_res['distance'], "item_name": item_search_res['entity']['item_name']} for
                       item_search_res in
                       (hybrid_search_result[0] if hybrid_search_result else [])]

            # 4.4 封装
            final_search_result.append({
                "extracted_name": item_name,
                "matches": matches
            })

        return final_search_result

#本质就是：拿到llm提取到的商品名到milvus里面去找 拿到之后 判断到底是放到confirm里面去还是放到option里面去     search_result里面有从milvus里面取出来的商品名和分数
    def _align(self, search_result: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        """
        主要职责：对齐
        怎么对齐？
        将什么样的商品名item_name放到confirmed
        将什么样的商品名item_name放到options
        将什么样的商品名item_name两个容器都不放
        制定规则：
        两个规则：1.如果从向量数据库中查到的商品名分数比如大于0.7 放到confirmed
        两个规则：2.如果从向量数据库中查到的商品名分数比如小于等于0.7大于0.45 放到options
                 3.如果从向量数据库中查到的商品名分数小于等于0.45 两个容器都不放
        疑问：TODO (后续RAG阈值调参)
         0.7 or 0.45如何给的?不应该拍着脑袋给。压测得到（构建数据集【询问的方式、llm提取到的商品名】 2. 构建阈值集 3.跑完整个流程：得到哪些阈值更适合构建的数据集）

        confirmed容器不应该出现两个一模一样的商品名--->下游检索【根本不需要两个一模一样的商品名】
        options容器中不能出现两个一模一样的商品名--->用户展示[也不应该展示两个一模一样的商品名]
        场景：confirmed中的商品名可能在options出现：如果某个商品名在confirmed中出现，不用在添加到options中（加在optional里面之前先判断是否在confirmed里面出现过）。——————————在confirmed出现 代表着在当前问题中很相似  加在optional里面 代表着下一个问题中的相似性很低
        记住：
        像options中添加的商品名满足三个条件 条件1：小于high阈值且大于options的阈值 条件2：该商品名不在options 条件3：不在confirmed中
        像confirmed中添加商品名的:条件1：阈值大于high(3个小条件) 条件2：该商品名不在confirmed中 条件3：不用考虑options的，哪怕这个商品名已经在options.只要能进入不到
        confirmed中添加



        Args:
            search_result:  向量数据库检索到的结果

        Returns:
          最终两个容器confirmed、options列表中的商品名
        """

        # 1. 定义两个容器
        confirmed = []
        options = []

        # 2. 遍历检索到的所有商品名的从milvus中的搜索结果
        for item_sea_res in search_result:
            # 2.1 获取extracted_name（LLM提取的商品名）
            llm_extract_item_name = item_sea_res.get('extracted_name')

            # 2.2 获取matches(某一个商品名下的搜索结果)
            item_name_matches = item_sea_res.get('matches')

            # 2.3 (可选) 对某一个商品名下的搜索结果根据分数进行降序排序      排序对象 对key字段排序 要倒序/反转
            item_name_matches_sorted = sorted(item_name_matches, key=lambda x: x['score'], reverse=True)

            # 2.4 (收集--->分数值大于0.7的搜索结果:高置信度)
            high = [h for h in item_name_matches_sorted if h.get('score') > self._config.item_name_high_confidence]

            # 2.5 高置信度的有
            if high:
                # 1) 是否从向量数据库中搜索到的商品名还和LLM提取到的相等，如果想等，最精准————————遍历 过程中 如果有一个相等直接返回 不会再问了 但是如果 遍历到最后也没有结果 就返回none
                extract = next((h for h in high if h.get('item_name') == llm_extract_item_name), None)

                if extract:  # 条件很难触发(有可能 概率低)  假如存在 将其存放进confirm里面 但是 万一之前在confirm里面已经存在了 那么要去重
                    picked = extract.get('item_name')
                    if picked not in confirmed:  # 去重（认为有重复的 去重）
                        confirmed.append(picked)
                elif len(high) == 1:#没有找到相等的 判断这个大于阈值的列表的元素个数是否等于1 如果只有一个并且比较大 那就是他
                    picked = high[0]['item_name']
                    if picked not in confirmed:
                        confirmed.append(picked)
                else:#不满足条件一 代表没找到相等的 不满足条件2代表不止一个但是又很大  差值要是大于阈值 取较大的 差值较小 全部候选
                    # 有多个分数值比较高的商品名[0.75,0.74,0.71]
                    top_score = high[0]['score']
                    if top_score - high[1]['score'] >= self._config.item_name_score_gap:
                        picked = high[0]['item_name']
                        if picked not in confirmed:
                            confirmed.append(picked)
                    else:
                        for h in high[:self._config.item_name_max_options]:
                            picked = h.get('item_name')
                            if picked not in options and picked not in confirmed:
                                options.append(picked)
            # 不是高置信度，有可能是中等置信，也有可能不是中等置信
            else:
                mid = [m for m in item_name_matches_sorted if
                       m['score'] >= self._config.item_name_mid_confidence  #高于中等自信 之前不在optopn里面 并且之前不在confirm里面 才把这些m对象 放在mid列表里面
                       and m.get('item_name') not in options
                       and m.get('item_name') not in confirmed]
                if mid:
                    for m in mid[:self._config.item_name_max_options]:
                        options.append(m.get('item_name'))  # 一次循环内部只留三个可选的

        return confirmed, options[:self._config.item_name_max_options]  # 最终只留三个可选的商品名给前端

    def _item_name_score_filter(self, confirmed: List[str], search_result: List[Dict[str, Any]]):

        """
        # RS12数字万用表和RS13数字万用表
        item_name:RS12数字万用表:0.90
        item_name:万用表:0.71
        item_name:RS13数字万用表:0.88
        Args:
            confirmed:
            search_result:[]上面的两个商品名在数据库里面检索到的所有的结果

        Returns:

        """

        # 1. 构建 商品名 → 最高分数 的映射
        item_name_score = {}
        for search_result in search_result:#遍历向量数据库去除的所有的数据
            matches = search_result.get('matches', [])
            for m in matches:
                score = m.get('score', 0)
                item_name = m.get('item_name')
                if item_name in confirmed:
                    item_name_score[item_name] = max(item_name_score.get(item_name, 0), score)

        # 2. 防御性检查：如果没有收集到任何分数，直接返回原始 confirmed    要不confirm里面没有 要不向量数据库里面检索的没有
        if not item_name_score:
            return confirmed

        # 3. 取出分数值最大的作为基准
        max_score = max(item_name_score.values())
        return [name for name, score in item_name_score.items() if
                max_score - score <= self._config.item_name_score_gap]


class ItemNameConfirmedNode(BaseNode):
    name = "item_name_confirmed_node"

    def __init__(self):  #构造方法来初始化提取器和对齐器
        super().__init__()
        self._extractor = _ItemNameExtractor()
        self._aligner = _ItemNameAligner()

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        主要职责：
        1. 利用LLM从用户原始查询中提取商品名以及改写原始问查询（我喜欢你）
        1.1 如果LLM提取到了商品名，才进行第2步 去milvus对齐
        1.2 如果LLM没有提取到商品名，直接返回
        2. 根据Milvus中存储的商品名进行对齐（目的：检索更加的准确：三路检索都会利用该节点提取到的商品名，因此直接用LLM提取到商品名的话 下游三路检索在过滤的时候，过滤条件极其不准确。导致检索到的噪音很多 LLM最终输出的幻觉很高）
        最终不是要LLM的商品名 而是要Milvus中存储的商品名：因为milvus中没一个chunK都会关联milvus自己的商品名
        3. 决策（该走下去，还是回头） 看confirmed和optional

        利用两个容器，产生三个分支：第一个分支去检索  第二个分支：给用户确认  第三个分支：抱歉（决定state字段到底返回不返回）
        1. confirmed:如果是精确的商品名--->给confirmed添加精确的商品名
        2. options:商品名不是精确，可是找到多个相似的---->给options中添加找到的多个不精确的商品名。

        state['answer']不要给，进行三路检索
        获取到三路检索结果
        把三路检索到的结果(RRF  RERANKER)给LLM
        LLM生成答案,在state['answer']
        state['answer']:就返回：
        1. 返回候选商品名【不精确】，给用户下一步确认使用
        2. 没有任何商品名，返回抱歉，没有找到您询问的关于任何商品的名字
        Args:
            state:
        Returns:
        """


        """
    关于上面的第二部 检索商品名 注意要和milvus里面的数据对齐 而不是直接使用LLM调用的结果
        1. 用户 query 进来，先用 LLM 做**商品名提取**（只是候选、是 “猜测值”，LLM 提取会有幻觉、别名、错写，不可信，不能直接当过滤条件）
2. 向量检索 Milvus，Milvus 返回一批 chunk，**每一条 chunk 元数据里本身就绑定了真实的 Milvus 侧商品名（来自入库时打进去的 metadata，不是 LLM 生成的）**
3. 拿 **Milvus 检索结果自带的真实商品名**，作为三路检索的过滤 / 对齐依据，而不是 LLM 吐出来的商品名字符串。

举例: LLM提取“数字万用表”，但库中记录的商品名是“RS-12数字万用表”或“RS-1F万用表”，检索时会查出所有相关产品，而非用户本意。
数据来源: 在kb_item_names_v1集合中，存储了所有商品的标准名称。
对齐目标: 最终使用的不是LLM提取的商品名，而是Milvus中存储的标准商品名。
"""


        # 1. 获取用户原始问题     在前端做一个限制 用户询问的时候 必须带着问问题的内容 不可为空
        original_query = state.get('original_query')
        session_id = state.get('session_id')

        # 2. 获取历史对话(mongodb)
        history_context = get_recent_messages(session_id=session_id, limit=10)  # 条数10 轮数是5
        formatted_history = []
        for history in history_context:
            role = history.get('role', '')
            text = history.get('text', '')
            formatted_context = f"角色:{role},内容:{text}"
            formatted_history.append(formatted_context)
        formatted_history_str = " ".join(formatted_history)

        # 3. 利用LLM进行商品名提取和查询重写
        llm_result: Dict[str, Any] = self._extractor.extract_item_name(original_query, formatted_history_str)

        # 3.1 获取LLM结果
        item_names = llm_result.get('item_names')
        rewritten_query = llm_result.get('rewritten_query')

        # 4. 根据item_names做判断
        if item_names:#如果item_names不为空 那么就去检索和对齐   返回给两个容器
            confirmed, options = self._aligner.search_and_align(item_names)
        else:
            confirmed, options = [], []

        # 5. 决策 （state传进去 因为要看关键字answer）
        self._decide(confirmed, options, state, rewritten_query, item_names)

        # 6. 更新state的历史对话(从MongoDB中查询出来)
        state['history'] = history_context
        return state

    def _decide(self, confirmed: List[str], options: List[str], state: QueryGraphState,
                rewritten_query: str, item_names: List[str]):
        """
        根据confirmed、options来判断是继续检索还是返回用户提示信息
        Args:
            confirmed:  已经确认的商品名列表
            options: 模糊的商品名列表
            state: 查询状态
            rewritten_query: 重写后的问题
            item_names: LLM提取到的商品名列表

        Returns:

        """

        if confirmed:#更新state里面的字段
            state['item_names'] = confirmed  # 对齐后的商品名
            state['rewritten_query'] = rewritten_query
        elif options:
            state["answer"] = (
                f"我不确定您指的是哪款产品。"
                f"您是在询问以下产品吗：{'、'.join(options)}？"
            )
        else:
            state["answer"] = "抱歉，我无法识别您询问的具体产品名称，请提供更准确的产品名称或型号。"


if __name__ == '__main__':
    item_name_confirmed_node = ItemNameConfirmedNode()
    init_state = {
         "original_query": "RS-12数字万用表和H3C LA2608 室内无线网关的操作区别是什么?"
        # "original_query": "RS-12数字万用表和RS-13数字万用表的区别?"
          #"original_query": "RS-12数字万用表如何测量电压以及HAK180的介质规格有哪些?"
        # "original_query": "RS-12数字万用表如何测量电压"  # 单个商品询问
    }
    llm_result = item_name_confirmed_node.process(init_state)

    print(llm_result)
