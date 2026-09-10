from functools import cache, lru_cache

from knowledge.service.upload_service import UpLoadService
from knowledge.service.query_service import QueryService
#依赖注入的模块 在上传的路由里面 如果 按照创建对象再调用方法来调用会在以后的业务调用中多次重复操作 如果写在方法外面 仅仅是在路由这个类里不用再多次创建和调用了 所以解决办法是 使用fastapi的依赖注入

@cache  # 缓存注解（将实例对象缓存一份:可能会出现oom:out of memory）实现单例效果       未来调用这个的时候只有第一次会创建 创建完成之后 放在缓存里面去 之后在缓存里面直接取出来
# @lru_cache # 缓存注解(淘汰机制：当缓存的数据量达到一定的阈值 根据lru算法将其缓存数据淘汰掉)减少oom的风险
def get_upload_file_service():
    return UpLoadService()

@cache
def get_query_service():#实例化成员
    return QueryService()
