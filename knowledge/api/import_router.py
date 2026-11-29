import os.path

import uvicorn
from fastapi import FastAPI, UploadFile, Depends, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from knowledge.core.paths import get_front_page_dir
from knowledge.schema.upload_schema import UploadResponse,TaskStatusResponse
from knowledge.service.upload_service import UpLoadService
from knowledge.core.deps import get_upload_file_service
from knowledge.processor.import_processor.exceptions import UnsupportedFormatError
from knowledge.utils.task_util import get_task_info


# 1. 创建fastapi实例
# 2. 注册路由（将上传请求以及查询导入任务的请求注册到fastapi实例上）
# 3. 利用uvicorn服务器启动fastapi


def create_app():
    """
    创建FastAPI实例
    Returns:
    FastAPI实例

    """

    # 1. 实例化
    app = FastAPI(description="掌柜智库导入的应用", version="v1.0")

    # 2. 跨域配置    （前后端分离的时候可能会出现跨域的问题 用此就不用更改后端服务的代码了）
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # ← 和 credentials=True 冲突    （*代表任意的源都可以访问）
        allow_credentials=False,  # 自定义cookies Authorization  tsl客户端证书信息   如果用true的话 剩下的三行都不能用通配符 要明确的指定
        allow_methods=["*"],  # ← 和 credentials=True 冲突  GET(获取资源)  POST(新增)  DELETE（删除） PUT（修改）
        allow_headers=["*"],  # ← 和 credentials=True 冲突   自定义的头字段 token  content-type:application/json
    )

    # 3. 挂载静态文件（import.html）
    page_dir = get_front_page_dir()

    if page_dir and os.path.exists(page_dir):   #mount挂载  前端访问front目录 自动去到page_dir去找静态文件
        app.mount("/front", StaticFiles(directory=page_dir))

    # 4. 注册路由
    register_router(app)

    # 5. 返回fastapi实例
    return app

#注册路由
def register_router(app: FastAPI):
    @app.get("/")    #装饰器函数  将网络请求和本地的函数绑定在一起了
    def hello_world():
        return {"flag": "success"}

    # 1. 上传请求
    @app.post("/upload", response_model=UploadResponse)
    def upload_endpoint(file: UploadFile,         #上传单个文件 如果上传多个的话看fastapi的官方文档
                        background_tasks: BackgroundTasks #后台任务
                        , upload_service: UpLoadService = Depends(get_upload_file_service)):#永远只有一个实例对象 由deps方法将其暴露出来了
        """
        处理文件的上传
        上传文件的原始名字：万用表的使用.pdf
        Returns:
        """
        # 1. 将上传的文件写入到本地临时目录以及远程MinIO   ——————-路由层 希望真正的逻辑写到service业务层里面去
        # 1.1 不支持的格式直接 400（service 层前置校验抛出），错误信息透传给前端
        try:
            task_id, import_file_path, file_dir = upload_service.process_upload_file(file)
        except UnsupportedFormatError as e:
            raise HTTPException(status_code=400, detail=str(e))

        # 2. 运行整个导入的图谱(耗时：节点多【pdf解析很慢】前端发请求的人来说 迟迟得不到这个请求的响应 下面根据任务id查询状态这个动作就完成不了)后台任务慢慢做
        background_tasks.add_task(upload_service.run_import_graph, task_id, import_file_path, file_dir)#fastapi的 background_tasks.add_task 添加个任务给后台

        # 3. 返回上传后的响应（数据模型）
        return UploadResponse(message=f"{file.filename}文件上传成功", task_id=task_id)
    #查询上传任务状态的请求
    @app.get("/status/{task_id}")
    def get_task_status_endpoint(task_id: str):
        """
        查询上传任务：前端会轮训的调用查询上传任务状态结构。（1.5s轮训一次）
        # 轮询:1.性能 2.实时性
        # 1.5s--->实时性一般、性能相比极短时间轮询高很多。（节点很耗时）
        Returns:
        """

        task_info = get_task_info(task_id)

        return TaskStatusResponse(**task_info)





if __name__ == '__main__':
    # param1:fastapi实例
    # param2:启动的服务器地址  定位是哪一台机器
    # param3:启动的服务端口    定位这台机器上的哪一个程序服务
    uvicorn.run(app=create_app(), host="0.0.0.0", port=8000, log_level="info")
