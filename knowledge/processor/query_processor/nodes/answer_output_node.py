from typing import List, Dict, Any, Tuple
from langchain_openai import ChatOpenAI
from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.task_util import set_task_result
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.prompts.query_prompt import ANSWER_PROMPT


class AnswerOutPutNode(BaseNode):

    name = "answer_output_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        核心逻辑：
        1，拿变量 2.推断是通过item-name-confirm-node节点来的 还是经过三路检索过来的 3.不管答案是在哪里来的 都要存储进mongodb （除了知道答案还可以通过state得到用户的问题）4.sse和stream两种输出 如果是流式将sse事件类型修改为final

        1. 从state中获取answer
        1.1 如果获取到了answer:--->没有进行三路检索[不用在生成答案，直接返回]-----【答案如何推送给前端：1.流式（直接将已经生成的内容都给前端）2.非流式（直接将已经生成的内容都给前端）】  ----在这一路起始体验上是一样的 回答的问题已经确定了大致为 ：我不理解您说的是什么 请您确认商品名
        1.2 如果没有获取answer---->进行了三路检索[需要调用LLM生成答案，在返回]----【答案如何推送给前端：1.流式推送（SSE）  2.非流式的(传统)】明显变化
        Args:
            state:

        Returns:

        """

        # 1. 获取是否是流式
        is_stream = state.get('is_stream')
        # 2. 获取任务id（一次查询认为是一次任务）
        task_id = state.get('task_id')

        # 3. 判断state中是否有answer     上面的那一个 找不到商品 返回的那一路
        if state.get('answer'):
            # 将答案推送出去
            self._push_exist_answer(task_id, is_stream, state)
            is_streamed = False
        else:#走三路检索的那一路   核心是调用LLM生成答案 再把答案更新到state中去   再选择用两种方式将答案推送出去
            # 3.2 组装提示词
            prompt = self._build_prompt(state)
            state['prompts'] = prompt  # 方便调试的时候看最终的提示词长什么样

            # 3.3 调用LLM(流式调用和非流式)
            self._generate_answer(prompt, task_id, state)
            is_streamed = is_stream

        # 4. 保存历史对话
        # 4.1 只要你问了问题 有答案(LLM生成 你生成)   不用返回值 只要存进去就好了 存到mongodb里面去
        self.save_history(state)

        # 5. 关闭sse通道(修改事件类型为FINAL)   告诉前端sse通道可以关闭了（适用于流式的 否则不用搭理）返回给前端的 前端拿到数据类型和数据会去做渲染
        if is_stream:       #如果是流式才会考虑将事件类型改为final  两情况：1.已经有答案了 在改为final的时候将答案返回前端发现是final 将data的数据拿出来展示 2.让LLM生成答案增量 由于生成的时候输出 那么最后不要再在final再做一边输出的展示
            # 5.1 已经流过（LLM生成的答案）
            if is_streamed:
                push_sse_event(task_id=task_id, event=SSEEvent.FINAL, data={})#final拿到外面来写是什么意思？
            # 5.2 没有流过(自己生成的答案)
            else:
                push_sse_event(task_id=task_id, event=SSEEvent.FINAL, data={"answer": state.get('answer')})

        # 6. 返回
        return state



#流式和非流式在底层的数据结构是不一样的
    def _push_exist_answer(self, task_id: str, is_stream: bool, state: QueryGraphState):
        """


        Args:
            self:
            task_id:
            is_stream:
            state:

        Returns:

        """

        # 1. 判断是非流式【普通的任务队列：任务结果队列_tasks_result】
        if not is_stream:
            set_task_result(task_id=task_id, key="answer", value=state.get('answer'))  # 在该处放

    def _build_prompt(self, state: QueryGraphState) -> str:

        max_context_chars = self.config.max_context_chars
        # 1. 获取用户原始问题（已经过了前置的商品名确认节点 所以问题肯定重写过了）
        user_query = state.get('rewritten_query')

        # 2. 获取商品名列表   万一是上面的那个answer节点那么就没有商品名
        item_names = state.get('item_names') or []

        # 3. 构建检索的上下文
        retrieval_context = state.get('reranked_docs') or []
        formatted_context, usage_chars = self._format_retrieval_context(retrieval_context, max_context_chars)

        # 4. 构建历史上下文
        chat_history_context = state.get('history') or []  # 从内存中获取历史对话（获取不到 一会儿再放）   #不从mongodb里面取出 而是在state内存里面取出：取得更快    数据源mongodb-》state-》用户取 只要去一次就可以 减少连接的次数
        formatted_history = self._format_chat_history(chat_history_context, usage_chars)#usage_chars 条件有限的情况下 优先得到构建检索的上下文  就不要构建历史上下文了

        # 5. 格式化提示词模版
        return ANSWER_PROMPT.format(
            context=formatted_context or "暂无检索到上下文",
            history=formatted_history or "暂无历史上下文",
            item_names=",".join(item_names),
            question=user_query
        )
#列表里面放的字典 字典里面的k是str
    def _format_retrieval_context(self, retrieval_context: List[Dict[str, Any]], max_context_chars: int) -> Tuple[
        str, int]:
        """
        格式化检索到的上下文
        【自己拼接一些元数据：供LLM学习，回答答案更准确】
        Args:
            retrieval_context: 检索到的上下文
            max_context_chars: 最大上下文的长度

        Returns:
            格式后的上下文

        """

        # 1. 遍历
        formatted_lines = []
        usage = 0
        for index, context in enumerate(retrieval_context, 1):

            # 1.1 获取内容
            content = context.get('content', "")

            # 1.2 判断内容
            if not content:
                continue

            # 1.3 获取元数据
            metadata_content = [f"[文档:{index}]"]

            # 1.4 定义其它元数据
            for meta_field, template in [("chunk_id", "[chunk_id={}]"),
                                         ("title", "[title={}]"),
                                         ("source", "[source={}]"),
                                         ("url", "[url={}]")]:
                # a. 获取各个元数据字段的值   转成字符串再用strip 因为chunk_id是整形的 整形的数据是没办法使用strip的
                filed_value = str(context.get(meta_field, "")).strip()

                # b.格式化模版中的占位符
                if filed_value:
                    metadata_content.append(template.format(filed_value))     #"[chunk_id={}]".format("123")？

            # 1.5 获取得分
            doc_score = context.get('score')

            # 1.6 判断得分  保留六位小数
            if doc_score is not None:
                metadata_content.append(f"[score={float(doc_score):.6f}]")

            # 1.7 构建完整行的数据（元数据+获取的内容）
            formatted_line = " ".join(metadata_content) + "\n" + content

            # 1.8 计算行与行之间的字符数(\n\n)        列表要是没有元素的话 我的分隔符就是零 除了第一行是零 第二行开始因为有内容所以为2
            sep_chars = 2 if formatted_lines else 0

            total_length = sep_chars + len(formatted_line)

            # 1.9 计算总长度  如果大于的话 下面的就不要了 只拼那么多  怕LLM超过窗口限制
            if usage + total_length > max_context_chars:
                break
            else:#否则的话 就拼接进去
                formatted_lines.append(formatted_line)
                usage += total_length#再来更新我们的usage  用过的加上当前行的

        return "\n\n".join(formatted_lines), max_context_chars - usage#更新还剩下多少上下文

    def _generate_answer(self, prompt: str, task_id: str, state: QueryGraphState):
        """
        调用LLM  生成答案 更新到state
        Args:
            prompt:  提示词
            task_id: 任务id
            state:

        Returns:

        """

        # 1. 获取LLM客户端
        try:
            llm_client = AIClients.get_llm_client(response_format=False)
        except ConnectionError as e:
            self.logger.error(f"获取LLM客户端失败 原因:{str(e)}")
            state['answer'] = "LLM暂无法回答"
            return

        # 2. 判断流式开关
        if state.get('is_stream'):
            # 2.1 流式调用
            # 获取llm的结果(stream)
            # 写入到sse队列
            state['answer'] = self._stream_llm(task_id, prompt, llm_client)

        else:
            # 2.2 非流式调用  /同步调用
            state['answer'] = self._invoke_llm(prompt, llm_client)
            # 写入到任务结果队列中(非流式调用)
            set_task_result(task_id=task_id, key="answer", value=state['answer'])

    def _invoke_llm(self, prompt: str, llm_client: ChatOpenAI) -> str:
        """
        非流式LLM调用
        Args:
            prompt:
            llm_client:

        Returns:

        """
        try:
            # 1. 同步调用
            llm_res = llm_client.invoke(prompt)

            # 2. 获取内容  前面 当这个对象里面没有这个属性 为空
            llm_content = getattr(llm_res, 'content', "") or ""

            # 3. 判断
            if not llm_content:
                return "LLM暂无法回答"

            return llm_content
        except Exception as e:
            return "LLM暂无法回答"

    def _stream_llm(self, task_id, prompt, llm_client) -> str:
        """
        流式调用
        Args:
            prompt:
            llm_client:

        Returns:

        """
        accelerate_delta = ""  # 获取全量数据
        try:
            # 1. 流式调用
            for chunk in llm_client.stream(prompt):

                # 1.1 获取片段的内容
                delta_text = getattr(chunk, 'content', "") or ""
                if delta_text:  # 增量放到sse队列
                    push_sse_event(task_id=task_id,
                                   event=SSEEvent.DELTA,
                                   data={"delta": delta_text}#流式输出的增量
                                   )
                    accelerate_delta += delta_text
        except Exception as e:
            return "LLM暂无法回答"

        return accelerate_delta

    def save_history(self, state: QueryGraphState):
        """
        保存历史对话（Q--->A）
        存储位置：mongodb对应kb001库下的chat_message表中
        Args:
            state:

        Returns:

        """
        # 1. 获取session_id
        session_id = state.get('session_id')

        # 2. 获取用户的查询问题
        user_query = state.get('original_query')

        # 3. 获取改写后的查询问题
        rewritten_query = state.get('rewritten_query')

        # 4. 获取商品名列表  有就有否则返回一个空列表
        item_names = state.get('item_names') or []
#不管q有还是a有都保存
        # 5.1 保存用户角色的消息
        try:
            save_chat_message(
                session_id=session_id,
                role="user",
                text=user_query,
                rewritten_query=rewritten_query,
                item_names=item_names
            )

            # 5.2 保存AI角色的消息
            save_chat_message(session_id=session_id,
                              role="assistant",
                              text=state.get('answer'),
                              rewritten_query=rewritten_query,
                              item_names=item_names
                              )
        except Exception as e:
            self.logger.error(f"保存历史对话到MongDB中失败 原因:{str(e)}")



#存储在mongodn里面的数据是多条的 每条又都是一个json结构也就是字典格式
    def _format_chat_history(self, chat_history_context: List[Dict[str, Any]], usage_chars: int) -> str:
        """
        格式化历史上下文
        Args:
            chat_history_context: 历史上下文
            usage_chars: 可用字符串长度 人家剩下给你的

        Returns:

        """

        formatted_lines = []
        used_chars = 0
        # 1. 遍历格式化后的文档
        role_map = {"user": "用户", "assistant": "助手"}
        for msg in chat_history_context:

            # 1.1 获取消息角色
            role = msg.get('role', '')

            # 1.2 获取消息内容 （角色对应的内容 看savehistory里面定义的）
            text = msg.get('text', '')

            # 1.3 获取格式化后的行  看有没有内容以及角色是否在角色表里面
            if not text or role not in role_map:
                continue

            formatted_line = f"{role_map[role]}: {text}"

            # 1.4 计算分割符长度   q和a之间只是换行只用了一个\n
            seperator_usage = 1 if formatted_lines else 0

            # 1.5 计算总长度
            total_usage = seperator_usage + len(formatted_line)

            if used_chars + total_usage > usage_chars:
                break

            formatted_lines.append(formatted_line)
            used_chars += total_usage

        return "\n".join(formatted_lines)
