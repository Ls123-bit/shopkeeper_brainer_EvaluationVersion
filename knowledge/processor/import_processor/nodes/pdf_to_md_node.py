# 1. 内置包 /标准库
import subprocess, time, json
from typing import Tuple
from pathlib import Path
# 2. 三方包/别人写好 公开发布的包 python本身不带 需要pip安装
# 3. 自己的包/自己的项目里面写的py文件 。文件夹 自己写的代码

from knowledge.processor.import_processor.base import BaseNode, setup_logging
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.processor.import_processor.exceptions import StateFieldError, PdfConversionError
#StateFieldError要不是空 要不是类型不匹配 专门用来对类型进行校验的

class PdfToMdNode(BaseNode):  #继承BaseNode类 ctrl+o重写里面的process方法
    name = "pdf_to_md_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:   #泛型T写为ImportGraphState
        """
        节点的处理逻辑入口
        :param state:
        :return:
        """

        # 核心逻辑（接收pdf的文件path 利用mineru解析工具将pdf解析成md）  在哪里获得path +解析之后更新到哪里去


        # 1. 获取导入文件的路径以及输出目录   _validate_state 方法返回值的类是元组  二元组
        import_file_path_obj, file_dir_obj = self._validate_state(state)  #校验状态 是否真的有 以及是否真的有效

        # 2. 执行mineru解析（命令： mineru -p input_path -o output_dir --source=local）   processed_code 主要是用来标记是否成功了 iont类型
        processed_code = self._execute_mineru_parse(import_file_path_obj, file_dir_obj)
        if processed_code != 0:#不成功
            raise PdfConversionError(message="MinerU解析PDF失败", node_name=self.name)

        # 3. 获取解析后md_path
        md_path = self._get_md_path(import_file_path_obj, file_dir_obj)

        # 4. 更新state["md_path"]
        state['md_path'] = md_path

        # 5. 返回state（更新完毕后）
        return state





    def _validate_state(self, state: ImportGraphState) -> Tuple[Path, Path]:
        """

        :param state: 导入图谱节点状态
        :return: 导入文件的路径以及输出目录
        Tuple[Path,Path]
        """

        self.log_step("step1", "准备校验和获取解析文件路径和输出目录")

        # 1. 获取解析的文件path
        import_file_path = state.get('import_file_path', '')#如果拿不到 就给一个空串，如果不指定的话 就会返回一个none

        # 2. 判断是否为空   （none和空串都会抛出异常 但是 上面处理后 自动转换为空串）
        if not import_file_path:
            raise StateFieldError(node_name=self.name, field_name='import_file_path', expected_type=str)

        # 3. 标准化解析文件的路径
        import_file_path_obj = Path(import_file_path)

        # 4. 判断是否是一个有效的路径
        if not import_file_path_obj.exists():
            raise StateFieldError(node_name=self.name, field_name='import_file_path', expected_type=str,
                                  message="解析文件的路径不存在")

        # 5. 获取输出文件目录
        file_dir = state.get('file_dir', '')

        # 6. 判断输出文件目录
        if not file_dir:
            # 6.1 获取导入文件的目录（默认值）   所在文件的路径的上一级 视为目录
            file_dir = import_file_path_obj.parent

        # 7. 标准化输出目录
        file_dir_obj = Path(file_dir)

        # 8. 判断是否是一个有效的目录
        if not file_dir_obj.exists():
            raise StateFieldError(node_name=self.name, field_name='file_dir', expected_type=str,
                                  message="输出目录不存在")

        self.logger.info(f"解析的文件路径{import_file_path}")
        self.logger.info(f"输出的文件目录{file_dir}")

        # 9. 返回校验通过的
        return import_file_path_obj, file_dir_obj

    def _execute_mineru_parse(self, import_file_path_obj: Path,
                              file_dir_obj: Path) -> int:
        """

        :param import_file_path_obj: 解析文件的path路径
        :param file_dir_obj:  解析后的文件输出目录
        :return:  状态[0或者非0]
        0:成功的（底层封装状态码）
        非0：失败的
        """
        # mineru -p input_path -o output_dir --source=local

        # 1. 定义cmd
        cmd = [
            "mineru",
            "-p",
            str(import_file_path_obj),
            "-o",
            str(file_dir_obj),
            "--source",
            "local"
        ]

        # 2. 利用子进程执行cmd命令(子进程解析的日志【正常日志和错误日志都要】)
        # 子进程（执行命令产生的日志[正常、错误日志通过一根管子]）-----管子----外部线程（_execute_mineru_parse）    （将子进程执行的日志转回来我现在的这个进程 不是外部进程里单纯的.log那么简单）
        start_time = time.time()
        proc = subprocess.Popen(args=cmd,

                                stdout=subprocess.PIPE,  # 接收正确日志   stdout是标准输出
                                stderr=subprocess.STDOUT,  # 接收错误日志  模块预先定义好的
                                text=True,  # 输出二进制字节流，输出字符串
                                errors="replace",  # 特殊的字符码替换成?、菱形  否则遇到不能解析的码直接就错误了
                                encoding="utf-8",  # utf-8进行解码
                                bufsize=1  # 实时输出。按 行输出 遇到\n换行符 就将日志产生出来
                                )

        # 3. 实时打印日志  line in用于迭代器循环 逐行读取管道输出   `proc.stdout`：管道文件对象（可迭代对象），连接子进程的输出。  `for line in proc.stdout`：迭代这个管道，**每读到完整一行日志，就把这一行文本赋值给变量`line`**。
        for line in proc.stdout:
            self.logger.info(f"MinerU解析产生的日志：{line}")

        processed_result = proc.wait()
        # 4. 主线程等待子进程做完（状态码0：成功 反之失败）
        end_time = time.time()
        if processed_result == 0:
            self.logger.info(f"MinerU解析PDF成功 耗时:{end_time - start_time:.2f}s")
        else:
            self.logger.info("MinerU解析PDF失败")

        return processed_result

    def _get_md_path(self, import_file_path_obj: Path, file_dir_obj: Path) -> str:
        r"""
        获取解析后md的路径
        :param import_file_path_obj:
        :param file_dir_obj:
        :return:
        md_path= D:\develop\develop\workspace\temp_dir\万用表的使用\hybrid_auto\万用表的使用.md

        Path:吉祥三包：name:全名[文件名字.后缀]   stem【文件名字，没有后缀】    suffix【文件的后缀】
        """

        file_name = import_file_path_obj.stem

        return str(file_dir_obj / file_name / "hybrid_auto" / f"{file_name}.md")#`f"{file_name}.md"` ：f‑string 格式化字符串 开头的**`f`**：标记这是 f 字符串（formatted string） **`{file_name}`**：把变量`file_name`的值直接嵌入到字符串里面


##########################################
# 测试
##########################################

if __name__ == '__main__':
    setup_logging()
    # 1. 构建节点实例
    pdf_to_md_node = PdfToMdNode()

    # 2. 构建该节点状态     使用的是字典
    init_state = {
        "import_file_path": r"F:\agent\0CODE\shopkeeper_brainer\knowledge\processor\import_processor\temp_dir\万用表的使用.pdf",
        "file_dir": r"F:\agent\0CODE\shopkeeper_brainer\knowledge\processor\import_processor\temp_dir\万用表的使用"
    }

    # 3. 直接调用process
    result = pdf_to_md_node.process(init_state)

    # 4. 序列化（将对象转成字符串） 反序列化（将字符串转成对象）
    result_str = json.dumps(result, indent=4, ensure_ascii=False)#indent是缩进的意思 ascii等于false 表示即使有中文字符也不会乱码的

    print(result_str)
