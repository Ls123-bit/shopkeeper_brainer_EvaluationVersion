import re
from typing import List, Dict, Any, Tuple
from urllib.parse import unquote
from langchain_openai import ChatOpenAI
from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.task_util import set_task_result
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.prompts.query_prompt import ANSWER_PROMPT

# 匹配【图片】/ [图片] 独立区块（从标记到文末或下一个二级标题）
_IMAGE_MARKER_RE = re.compile(r"(?:【\s*图片\s*】|\[\s*图片\s*\])")
_IMAGE_BLOCK_RE = re.compile(
    r"(?:\r?\n)*[ \t]*(?:【\s*图片\s*】|\[\s*图片\s*\])[ \t]*(?P<body>[\s\S]*?)(?=\r?\n##\s|\Z)"
)
# 尖括号包裹的完整 URL（兼容路径含空格与括号）
_ANGLE_URL_RE = re.compile(r"<(https?://[^<>\r\n]+)>")
# Markdown 图片：优先匹配以图片后缀结尾的 URL（兼容路径内含括号，如华为手册文件名）
_MD_IMAGE_EXT_RE = re.compile(
    r"!\[[^\]]*\]\((https?://[^\r\n]+?\.(?:jpg|jpeg|png|webp|gif|bmp|svg)(?:\?[^\s\)\r\n]*)?)\)",
    re.IGNORECASE,
)
# Markdown 图片兜底（无常见后缀的假链，如 ![图](https://example.com/img)）
_MD_IMAGE_FALLBACK_RE = re.compile(r"!\[[^\]]*\]\((https?://[^\)\r\n]+)\)")
# 裸 URL 匹配
_BARE_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
# 裸图片后缀 URL（含常见图片扩展名）
_BARE_IMAGE_URL_RE = re.compile(
    r"https?://[^\s<>\"'\)\]]+?\.(?:jpg|jpeg|png|webp|gif|bmp|svg)(?:\?[^\s<>\"'\)\]]*)?",
    re.IGNORECASE,
)
# 流式输出中可能被切开的半截图片标记后缀（如 "【"、"【图"、"[图片"）
_PARTIAL_MARKER_TAIL_RE = re.compile(r"(?:【\s*图?片?\s*|\[\s*图?片?\s*)$")


def _clean_url(url: str) -> str:
    return (url or "").strip().rstrip(".,;。，；>）)]")


def _normalize_url(url: str) -> str:
    return unquote(_clean_url(url))


def _build_context_pools(reranked_docs: List[Dict[str, Any]] | None) -> Tuple[str, str]:
    """拼接本次检索上下文的原文池与 URL 解码池，用于白名单校验。"""
    parts: List[str] = []
    for doc in reranked_docs or []:
        if not isinstance(doc, dict):
            continue
        content = doc.get("content")
        if content:
            parts.append(str(content))
        meta_url = doc.get("url")
        if meta_url:
            parts.append(str(meta_url))
    raw_pool = "\n".join(parts)
    return raw_pool, unquote(raw_pool)


def _is_url_grounded(url: str, pool_raw: str, pool_unquoted: str) -> bool:
    """判断候选图片 URL 是否真实出现在本次 reranked_docs 上下文中。"""
    cleaned = _clean_url(url)
    if not cleaned or not cleaned.startswith(("http://", "https://")):
        return False
    if not pool_raw:
        return False
    norm = _normalize_url(cleaned)
    return (cleaned in pool_raw) or (norm in pool_unquoted)


def _extract_urls_from_image_block(body: str) -> List[str]:
    """从【图片】区块正文中提取候选 URL（去重保序，兼容尖括号、Markdown、含空格路径）。"""
    candidates: List[str] = []
    # 1. Markdown 图片（含带括号的路径）
    for m in _MD_IMAGE_EXT_RE.finditer(body):
        candidates.append(m.group(1))
    stripped = _MD_IMAGE_EXT_RE.sub("", body)
    for m in _MD_IMAGE_FALLBACK_RE.finditer(stripped):
        candidates.append(m.group(1))
    stripped = _MD_IMAGE_FALLBACK_RE.sub("", stripped)
    # 2. 尖括号完整 URL（支持路径含空格）
    for m in _ANGLE_URL_RE.finditer(stripped):
        candidates.append(m.group(1))
    stripped = _ANGLE_URL_RE.sub("", stripped)
    # 3. 逐行提取裸 URL（整行以 http(s):// 开头时保留完整行以支持路径含空格）
    for line in stripped.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        if line_s.startswith(("http://", "https://")):
            candidates.append(line_s)
        else:
            for m in _BARE_URL_RE.finditer(line_s):
                candidates.append(m.group(0))

    urls: List[str] = []
    seen = set()
    for raw in candidates:
        cleaned = _clean_url(raw)
        if not cleaned:
            continue
        norm = _normalize_url(cleaned)
        if norm not in seen:
            seen.add(norm)
            urls.append(cleaned)
    return urls


def sanitize_answer_images(
    answer: str, reranked_docs: List[Dict[str, Any]] | None
) -> str:
    """图片 URL 白名单后置校验（全文拦截）：
    1. 校验【图片】/[图片] 区块中的所有 URL，仅放行真实出现在 reranked_docs 中的链接；
       若删完后无合法链接，连同【图片】标题一并移除；
    2. 校验正文中的 Markdown 图片与裸图片 URL，剔除不在白名单中的伪造链接。
    """
    if not answer:
        return answer

    pool_raw, pool_unquoted = _build_context_pools(reranked_docs)

    # 1. 抽取并清洗所有【图片】区块，收集去重后的合法图片 URL
    valid_block_urls: List[str] = []
    seen_block = set()

    def _collect_block(match: re.Match) -> str:
        body = match.group("body") or ""
        for u in _extract_urls_from_image_block(body):
            if _is_url_grounded(u, pool_raw, pool_unquoted):
                norm = _normalize_url(u)
                if norm not in seen_block:
                    seen_block.add(norm)
                    valid_block_urls.append(u)
        return ""

    body_text = _IMAGE_BLOCK_RE.sub(_collect_block, answer)

    # 2. 清洗正文中的 Markdown 图片（优先带后缀，再兜底）
    def _filter_md_image(match: re.Match) -> str:
        url = match.group(1)
        return match.group(0) if _is_url_grounded(url, pool_raw, pool_unquoted) else ""

    body_text = _MD_IMAGE_EXT_RE.sub(_filter_md_image, body_text)
    body_text = _MD_IMAGE_FALLBACK_RE.sub(_filter_md_image, body_text)

    # 3. 清洗正文中的尖括号图片 URL 与裸图片 URL
    def _filter_angle_url(match: re.Match) -> str:
        url = match.group(1)
        if _BARE_IMAGE_URL_RE.fullmatch(_clean_url(url)):
            return match.group(0) if _is_url_grounded(url, pool_raw, pool_unquoted) else ""
        return match.group(0)

    def _filter_bare_image_url(match: re.Match) -> str:
        url = match.group(0)
        return match.group(0) if _is_url_grounded(url, pool_raw, pool_unquoted) else ""

    body_text = _ANGLE_URL_RE.sub(_filter_angle_url, body_text)
    body_text = _BARE_IMAGE_URL_RE.sub(_filter_bare_image_url, body_text)

    # 4. 规整多余空行，并在存在合法图片时重新拼接干净的【图片】区块
    body_text = re.sub(r"\n{3,}", "\n\n", body_text).strip()
    if valid_block_urls:
        image_block = "【图片】\n" + "\n".join(valid_block_urls)
        return f"{body_text}\n\n{image_block}" if body_text else image_block
    return body_text


def _split_safe_stream_prefix(pending: str) -> Tuple[str, str]:
    """拆分可安全立即推送的前缀与可能构成半截【图片】标记的尾部。"""
    m = _PARTIAL_MARKER_TAIL_RE.search(pending)
    if m:
        return pending[:m.start()], pending[m.start():]
    return pending, ""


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

        reranked_docs = state.get('reranked_docs') or []

        # 2. 判断流式开关
        if state.get('is_stream'):
            # 2.1 流式调用：遇【图片】前实时推 DELTA，遇后缓冲校验再推出，结束后全文清洗入 state
            state['answer'] = self._stream_llm(task_id, prompt, llm_client, reranked_docs)

        else:
            # 2.2 非流式调用 / 同步调用：生成后执行图片 URL 白名单全文清洗
            raw_answer = self._invoke_llm(prompt, llm_client)
            state['answer'] = sanitize_answer_images(raw_answer, reranked_docs)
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

    def _stream_llm(
        self,
        task_id: str,
        prompt: str,
        llm_client: ChatOpenAI,
        reranked_docs: List[Dict[str, Any]] | None = None,
    ) -> str:
        """
        流式调用：
        - 遇到【图片】/[图片] 标记前，正常逐块推送 SSEEvent.DELTA；
        - 遇到图片标记后开始缓冲直至流结束，经白名单校验后再一次性推送合法【图片】区块；
        - 返回值始终为经全文白名单清洗后的完整答案，用于 state['answer'] 与历史入库。
        """
        full_text = ""
        pending_tail = ""
        buffering_images = False
        pushed_any = False
        try:
            for chunk in llm_client.stream(prompt):
                delta_text = getattr(chunk, 'content', "") or ""
                if not delta_text:
                    continue
                full_text += delta_text

                if buffering_images:
                    continue

                pending_tail += delta_text
                marker_match = _IMAGE_MARKER_RE.search(pending_tail)
                if marker_match:
                    before_marker = pending_tail[:marker_match.start()]
                    if before_marker:
                        push_sse_event(
                            task_id=task_id,
                            event=SSEEvent.DELTA,
                            data={"delta": before_marker},
                        )
                        pushed_any = True
                    pending_tail = ""
                    buffering_images = True
                else:
                    safe_prefix, pending_tail = _split_safe_stream_prefix(pending_tail)
                    if safe_prefix:
                        push_sse_event(
                            task_id=task_id,
                            event=SSEEvent.DELTA,
                            data={"delta": safe_prefix},
                        )
                        pushed_any = True
        except Exception as e:
            return "LLM暂无法回答"

        sanitized = sanitize_answer_images(full_text, reranked_docs)

        if buffering_images:
            # 仅把校验通过后的合法【图片】区块推给前端；无合法图则不推送
            block_match = _IMAGE_BLOCK_RE.search(sanitized)
            if block_match:
                valid_block = block_match.group(0).strip()
                prefix = "\n\n" if pushed_any else ""
                push_sse_event(
                    task_id=task_id,
                    event=SSEEvent.DELTA,
                    data={"delta": f"{prefix}{valid_block}"},
                )
        elif pending_tail:
            # 流结束仍未构成完整【图片】标记，把尾部安全文本冲刷出去
            push_sse_event(
                task_id=task_id,
                event=SSEEvent.DELTA,
                data={"delta": pending_tail},
            )

        return sanitized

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
