import asyncio

import uvicorn, os
from typing import Union
from fastapi import FastAPI, UploadFile, Depends, BackgroundTasks, Request,HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from knowledge.core.paths import get_front_page_dir
from knowledge.schema.query_schema import QueryRequest, StreamSubmitResponse, QueryResponse
from knowledge.core.deps import get_query_service
from knowledge.service.query_service import QueryService
from knowledge.utils.sse_util import create_sse_queue, sse_generator


def create_app():
    """
    创建FastAPI实例
    Returns:
    FastAPI实例

    """

    # 1. 实例化
    app = FastAPI(description="掌柜智库查询的应用", version="v1.0")

    # 2. 跨域配置
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # ← 和 credentials=True 冲突
        allow_credentials=False,  # 自定义cookies Authorization  tsl客户端证书信息
        allow_methods=["*"],  # ← 和 credentials=True 冲突  GET(获取资源)  POST(新增)  DELETE（删除） PUT（修改）
        allow_headers=["*"],  # ← 和 credentials=True 冲突   自定义的头字段 token  content-type:application/json
    )

    # 3. 挂载静态文件（import.html）
    page_dir = get_front_page_dir()

    if page_dir and os.path.exists(page_dir):
        app.mount("/front", StaticFiles(directory=page_dir))

    # 4. 注册路由
    register_router(app)

    # 5. 返回fastapi实例
    return app
def register_router(app: FastAPI):
    @app.get("/")
    def hello_world():
        return {"flag": "success"}
#让fastapi实例来处理我们的请求      #方法加了async后  调用这个方法的人要么还在异步里面  要不把他放在事件循环里面
    @app.post("/query")     #一个线程是我们的外部的线程 一个线程是内部 我们这个后台任务里面 一个线程来执行后台的任务run_query_graph
    async def query(request: QueryRequest,     #最主要的目的是赶紧把任务id返回出去 让后台的线程慢慢去执行代码
                    background_tasks: BackgroundTasks,#想让我们的任务在fastapi的线程池中执行 所以在这里写一个后台管理任务？ todo
                    service: QueryService = Depends(get_query_service),
                    ) -> Union[                  #返回对象看看is_stream是不是开着呢 如果是的话StreamSubmitResponse 否则：QueryResponse
        StreamSubmitResponse, QueryResponse]:  # FastAPI:自动将json格式的字符串反序列化为指定的约束schema  将json里面的三个字段映射到对象的三个属性上去了
        """
        处理查询请求
        Args:
            request: 前端发送的请求数据（服务端用对象接收）
            background_tasks： FastAPI提供的后台任务对象
            service： 查询业务组件对象


        Returns:

        """

        # 1. 获取session_id   得到id就用 得不到就自己生成  generate_session_id静态方法不需要实例来调 但是需要一个类来调用 service是这个类的类型 service: QueryService = Depends(get_query_service),
        session_id = request.session_id or service.generate_session_id()

        # 2. 获取任务id 是服务端生成的 前端没有生成
        task_id = service.generate_task_id()

        # 3. 如果是流式调用
        # 3.1 流式调用
        if request.is_stream:
            # a. sse队列创建出来(容器中任务id和队列的对应关系也有了)
            create_sse_queue(task_id=task_id)

            # b. 利用fastapi的background启动的线程执行查询任务   让后台的线程慢慢去执行代码 把任务加到后台 让后台的线程去执行的时候 对于外面处理请求的时候 后台又有线程来处理run_query_graph  线程往下走把我们的任务id返回出去
            background_tasks.add_task(service.run_query_graph,#需要一个个token输出 耗时较久 所以放在后台任务里面去
                                      session_id=session_id,
                                      task_id=task_id,
                                      query=request.query,
                                      is_stream=request.is_stream)
            return StreamSubmitResponse(message="查询请求已经提交", session_id=session_id, task_id=task_id)

        # 3.2 非流式调用(直接用当前线程运行查询流程 不启动一个新线程执行--->合理?。不合理：不是只有流式慢 非流式也慢 )#我们的核心诉求是query这个接口赶紧返回一个task_id给我
        else:

            # a. 运行查询的pineline
            # 获取当前事件循环对象(uvicorn)    任务放在一个新的线程 否则线程处理请求后迟迟得不到响应 如果不及时的将请求的响应返回出去会生成两个问题：1.没办法再调用下一个接口了（没有返回taskid）2.下一个请求再过来 也会阻塞住 又来了一个请求  另外一个人另外一个客户端也会阻塞住  不让其和当前的线程一起执行
            loop = asyncio.get_event_loop()#run_in_executor在执行器 线程池的线程里面去执行
            await loop.run_in_executor(None, service.run_query_graph, session_id, task_id, request.query,
                                       request.is_stream)
            # b. 从任务结果队列中获取答案
            answer = service.get_task_result(task_id)
            # c. 返回查询响应结果对象
            return QueryResponse(message="查询请求已经处理完了", session_id=session_id, answer=answer)#不管是提前预置的答案还是llm生成的答案 在非流式的情况下我们都把他存到了任务结果队列来  在路由层拿不到state但是可以拿到任务结果队列

    @app.get("/stream/{task_id}")
    async def stream(task_id: str, request: Request) -> StreamingResponse:
        """
        返回sse协议要的数据包：流式+yield使用 最佳搭配   （利用生成器yield返回）
        1. 如何返回（直接返回）利用生成器yield返回(未来给的数据包通过yield返回)
        2. 返回注意事项："event:自定义\ndata:自定义\n\n"
        Args:
            task_id: 任务id
            StreamingResponse:将后端组合的sse协议格式的数据 返回给前端

        Returns:

        """
        return StreamingResponse(content=sse_generator(task_id, request), media_type="text/event-stream")
#streamingresponse拿到数据 将数据推送给前端  sse_generator消费者 有一段逻辑从队列里面取数据封装为sse协议要的数据包 交给StreamingResponse 返回给前端



    @app.get("/history/{session_id}")
    async def get_history(#得到当前session_id对应的历史对话
            session_id: str, limit: int = 50,
            service: QueryService = Depends(get_query_service),
    ):
        try:
            items = service.get_history(session_id, limit)
            return {"session_id": session_id, "items": items}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"history error: {e}")

    @app.delete("/history/{session_id}")
    async def clear_chat_history(#清除当前session_id对应的历史对话
            session_id: str,
            service: QueryService = Depends(get_query_service),
    ):
        count = service.clear_history(session_id)
        return {"message": "History cleared", "deleted_count": count}


if __name__ == '__main__':
    uvicorn.run(create_app(), host="0.0.0.0", port=8001)
