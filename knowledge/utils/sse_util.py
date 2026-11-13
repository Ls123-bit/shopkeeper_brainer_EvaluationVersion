import asyncio
import json
import logging
import queue
from typing import Dict, Any, Optional, AsyncGenerator
from fastapi import Request

#SSE的方法好好看下 mongo_history的可以不看
class SSEEvent:
    PROGRESS = "progress"  # 任务节点进度
    DELTA = "delta"  # LLM 流式输出增量
    FINAL = "final"  # 最终完整答案


# 全局 SSE 任务队列存储
# Key: task_id, Value: queue.Queue存放这个任务的一个容器 一个队列     专门用于存放不同任务的不同队列的
_task_stream: Dict[str, queue.Queue] = {}


def get_sse_queue(task_id: str) -> Optional[queue.Queue]:
    """获取指定任务的队列"""
    return _task_stream.get(task_id)


def create_sse_queue(task_id: str) -> queue.Queue:
    """创建并注册一个新的 SSE 队列"""
    # 获取队列对象（队列 阻塞队列(非阻塞队列asyncio.Quene()：想要往里放生产者必须在一个事件循环里面 想要从里面取 消费者也要在一个事件循环里面)）    一个任务一个队列

    q = queue.Queue()#模块.类名
    _task_stream[task_id] = q  #_task_stream是一个全局字典容器 key为task_id     value是刚刚建好的队列对象q  任务编号`task_id`和队列实例`q`做绑定。以后代码任何地方，只要拿到 task_id，就可以：q = _task_stream[task_id]

    return q


def remove_sse_queue(task_id: str):
    """移除指定任务的队列
    不存在 key 默认返回 None
    """
    _task_stream.pop(task_id, None)


def _sse_pack(event: str, data: Dict[str, Any]) -> str:
    """打包 SSE 消息格式"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"

#如果是sse队列：调用这个api  sse的数据格式必由两部分组成 第一部分是你的事件 第二就是具体的数据
def push_sse_event(task_id: str, event: str, data: Dict[str, Any]):
    """
    通过 task_id 推送事件到 SSE 队列
    """
    # 1. 获取 SSE 队列  （根据任务id将你的sse队列拿出来）
    stream_queue = get_sse_queue(task_id)

    # 2. 队列存在
    if stream_queue:
        # 3. 将事件推送到队列  调用方调用push_sse_event   将调用方传过来的事件和数据暂时存到一个队列里面去  队列里面放字典结构
        stream_queue.put({"event": event, "data": data})


async def sse_generator(task_id: str, request: Request) -> AsyncGenerator:
    """
    流式输出结果的消费者
    1. 从sse队列中获取结果
    2. 封装队列中的数据以及事件类型为sse协议的数据包格式
    3. 将封装好的数据包yield出去
    Args:
        task_id: 任务id

    Returns:
        AsyncGenerator:异步生成器对象

    """

    # 1. 根据任务id 获取任务队列对象
    sse_queue = _task_stream.get(task_id)

    # 2. 校验
    if sse_queue is None:
        return

    loop = asyncio.get_event_loop()

    # 3. 让当前线程一直从队列中获取数据【如果队列一旦有数据，就直接获取，如果队列没有数据，等一会，在问一下】
    try:
        while True:

            # 3.1 判断前端sse连接是否关闭（主动探测）--->FastApI:可以感知到：request
            if await request.is_disconnected():
                return
            try:
                # 3.2 从队列中获取(阻塞队列---)为了让事件循环不阻塞（把在sse里面拿数据的时间交给一个线程来做loop里面创建的），  本意想让其进行io的时候别阻塞 但是现在还是会阻塞 方法的async相当于没加
                msg = await loop.run_in_executor(None, sse_queue.get, True, 1)
                # 3.3 获取事件类型
                event_type = msg.get('event')
                # 3.4 获取事件数据
                event_data = msg.get('data')
                # 3.5 打包返回
                yield _sse_pack(event_type, event_data)  # 打包并且通过yield返回
            except queue.Empty:#为了捕获get这个api
                logging.info(f"队列为空...请稍等")
                continue
    except  (ConnectionResetError, BrokenPipeError) as e:#为了整块代码  连接重置错误 /数据写不进去了 管子爆表
        # 客户端中断 关闭了窗口或者浏览器
        return

    except asyncio.CancelledError:
        # 服务端中断 协程被取消 重新抛出，让外层知道它被成功取消()  服务端异常raise出去 因为上面还有人吊着他
        raise
    finally:
        remove_sse_queue(task_id)#从容器里面exit把kv移除掉
