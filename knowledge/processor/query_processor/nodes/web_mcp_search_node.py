import asyncio
import json
from json import JSONDecodeError
from typing import Tuple, List, Dict, Any,Union
from agents.mcp import MCPServerStreamableHttp

from knowledge.processor.query_processor.base import BaseNode, T
from knowledge.processor.query_processor.state import QueryGraphState
from knowledge.processor.query_processor.exceptions import StateFieldError

#只是搜索 没有检索
class WebMcpSearchNode(BaseNode):
    name = "web_mcp_search_node"

    def process(self, state: QueryGraphState) ->Union[QueryGraphState,Dict[str, Any]] :

        # 1. 参数校验
        rewritten_query, item_names = self._validate_state(state)

        # 2. 定义并且执行mcp的调用
        # 调用方调用一个async修饰的方法，有且只有两种方式：方式一：继续添加await适用于调用方也是异步的 会向上传播（返回一个协程对象 不会立马执行 协程对象里面的异常代码都不会走https://www.doubao.com/thread/x51ncDO69IVuXw9zl）  方式二：将这个方法放到异步环境中(调用方是同步)
        #process方法是同步的  再await向上传播了  传的整个链路全是async
        web_search_results = asyncio.run(self._execute_mcp_server(rewritten_query))

        # 3. 判断  如果空列表没元素  返回state
        if not web_search_results:
            return {}  # langgraph 语义：本轮无更新（避免与并行节点的精确更新撞 key）

        # 4. 返回   在网络上直接拿到结果 不用再更新了 直接返回结果
        return {"web_search_docs": web_search_results}

    def _validate_state(self, state: QueryGraphState) -> Tuple[str, List[str]]:
        # 1. 用户的问题（LLM重写后的）
        rewritten_query = state.get('rewritten_query')

        # 2. 获取商品名列表
        item_names = state.get('item_names')

        # 3. 校验
        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(node_name=self.name, field_name='rewritten_query', expected_type=str)

        if not item_names or not isinstance(item_names, list):
            raise StateFieldError(node_name=self.name, field_name='item_names', expected_type=list)

        return rewritten_query, item_names

#本身上也是一路检索 返回的应该和其他两路的检索的结果的数据类型是一样的
    async def _execute_mcp_server(self, rewritten_query: str) -> List[Dict[str, Any]]:
        """
        执行MCP服务
        注意：一个MCP服务下可能有多个工具（工具:就是函数）
        Args:
            rewritten_query:

        Returns:

        """

#这个方法比较麻烦 需要创建客户端 建立连接 调用工具 关闭连接
        # # 1. 定义MCP客户端(StreamableHttp方式)
        # mcp_client= MCPServerStreamableHttp(
        #         name="联网搜索",  # MCP客户端名字
        #         params={  # 提供MCP服务的第三方平台的api_key和base_url
        #             "url": self.config.mcp_dashscope_base_url,
        #             "headers": {"Authorization": f"Bearer {self.config.openai_api_key}"},
        #             "timeout": 60,  # 超时时间
        #         },
        #         cache_tools_list=True,  # 缓存MCP服务下的工具列表的,加速 （只有第一次去找这个mcp服务下的所有的工具列表 之后就会缓存在客户端这边来了） （一个MCP服务下的工具会有多个 如果每次来任务都要去远程发送个请求问工具列表里面有哪些请求 拿过来看有哪些工具 决定用哪些工具 有点慢 ）
        #         max_retry_attempts=3,  # 重试次数
        # )
        #   #建立连接 客户端和服务端
        #   await mcp_client.connect()
        #     # 2. 调用工具   因为call_tool方法定义的时候前面加了async  那么调用的时候 就必须在前面加上一个await  ————————>如果某个方法的内部有await关键字 那么这个方法也要加上async关键字async def _execute_mcp_server
        # try:
        #     web_search_result = await mcp_client.call_tool(tool_name="bailian_web_search",
        #                                                    arguments={"query": rewritten_query, "count": 3})#arguments的参数会给bailian_web_search这个工具
        #
        #
        # #关闭连接
        # finally:
        #      await mcp_client.cleanup()写在finally 不调用成功与否都要关闭连接



#比较方便 自动建立连接 自动建立连接之后 把我们的连接关闭  如果是上下文管理器就好了（自动执行里面的代码 之前 把链接建立好 将代码执行完（正常执行完毕和错误）都会把连接关闭掉）
        # 1. 定义MCP客户端(StreamableHttp方式)
        async with MCPServerStreamableHttp(
                name="联网搜索",  # MCP客户端名字
                params={  # 提供MCP服务的第三方平台的api_key和base_url
                    "url": self.config.mcp_dashscope_base_url,
                    "headers": {"Authorization": f"Bearer {self.config.openai_api_key}"},
                    "timeout": 60,  # 超时时间
                },
                cache_tools_list=True,
                # 缓存MCP服务下的工具列表的,加速 （只有第一次去找这个mcp服务下的所有的工具列表 之后就会缓存在客户端这边来了） （一个MCP服务下的工具会有多个 如果每次来任务都要去远程发送个请求问工具列表里面有哪些请求 拿过来看有哪些工具 决定用哪些工具 有点慢 ）
                max_retry_attempts=3,  # 重试次数
        ) as mcp_client:

            # 2. 调用工具   因为call_tool方法定义的时候前面加了async  那么调用的时候 就必须在前面加上一个await  ————————>如果某个方法的内部有await关键字 那么这个方法也要加上async关键字async def _execute_mcp_server
            web_search_result = await mcp_client.call_tool(tool_name="bailian_web_search",
                                                           arguments={"query": rewritten_query,
                                                                      "count": 3})  # arguments的参数会给bailian_web_search这个工具



            # 3. 解析数据
            # 3.1 获取文本内容块对象  content得到的是个列表 里面只有一个对象
            text_content = web_search_result.content[0]
            if not text_content:#如果为空 返回空列表
                return []

            # 3.2 获取文本内容块对象的内容
            text_content_text = text_content.text
            if not text_content_text:
                return []

            # 3.3 反序列化  json转成字典
            try:
                text_content_obj: Dict[str, Any] = json.loads(text_content_text)

                # 3.4 获取真正的网页内容
                pages = text_content_obj.get('pages', [])#如果没有pages 返回空列表
                if not pages:#如果pages没东西 返回空列表
                    return []

                # 3.5 遍历
                web_search_results = []
                for page in pages:#得到字典对象
                    web_search_results.append({
                        "snippet": page.get('snippet', '').strip(),#有给 无空``
                        "title": page.get('title', '').strip(),
                        "url": page.get('url', '').strip(),
                    })
                return web_search_results
            except JSONDecodeError as e:
                self.logger.error(f"web_search检索失败 失败信息：{e.msg} 失败的内容:{e.doc} 失败的位置：{e.pos}")
                return []


if __name__ == '__main__':
    web_search_node = WebMcpSearchNode()

    mock_state = {
        "rewritten_query": "RS-12 数字万用表如何测量直流电压？",
        "item_names": ["RS-12 数字万用表"],
    }

    web_search_node.process(mock_state)
