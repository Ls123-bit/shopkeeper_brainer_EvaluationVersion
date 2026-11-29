"""
多格式解析节点

docx/xlsx/pptx/txt/html/扫描件图片统一走这里：
1. 从 state 拿到 import_file_path / file_dir
2. DocumentParserFactory 按后缀选解析器
3. 解析器产出 {file_dir}/{stem}_parsed/{stem}.md
4. 把 md_path / parser_name 写回 state，汇入下游 md_to_img_node -> document_split_node -> ...

设计要点：
- 解析器是 state-agnostic 的纯类（可独立单测），本节点负责 ParseResult -> state 的映射
- 解析失败 fail-fast（DocumentParseError / UnsupportedFormatError 直接抛出）
"""

from pathlib import Path
from typing import Tuple

from knowledge.processor.import_processor.base import BaseNode, setup_logging
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.processor.import_processor.exceptions import StateFieldError
from knowledge.processor.import_processor.parsers.factory import get_parser_factory


class ParseToMdNode(BaseNode):
    name = "parse_to_md_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        节点的处理逻辑入口
        :param state:
        :return:
        """

        # 1. 校验并获取输入文件路径与输出目录
        import_file_path_obj, file_dir_obj = self._validate_state(state)

        # 2. 工厂按后缀选择解析器
        parser_factory = get_parser_factory()
        parser = parser_factory.get_parser(import_file_path_obj.suffix)
        self.log_step("step2", f"选中解析器: {parser.name}")

        # 3. 解析成 Markdown（产物落在 {file_dir}/{stem}_parsed/ 下）
        self.log_step("step3", f"开始解析 {import_file_path_obj.name}")
        parse_result = parser.parse(import_file_path_obj, file_dir_obj)

        # 4. 非致命警告只打日志（warnings 不进 state，前端保持最小改动）
        for warning in parse_result.warnings:
            self.logger.warning(f"[{parser.name}] {warning}")

        # 5. 更新 state：md_path 供下游 md_to_img_node 使用，parser_name 便于任务日志排查
        state['md_path'] = str(parse_result.md_path)
        state['parser_name'] = parse_result.parser_name

        # 6. 返回 state
        return state

    def _validate_state(self, state: ImportGraphState) -> Tuple[Path, Path]:
        """
        校验 state 中必须的 import_file_path / file_dir 字段

        :return: (导入文件路径, 输出目录)
        """
        self.log_step("step1", "准备校验和获取解析文件路径和输出目录")

        # 1. 获取文件 path（缺失统一抛 StateFieldError，风格与 pdf_to_md_node 一致）
        import_file_path = state.get('import_file_path', '')
        if not import_file_path:
            raise StateFieldError(node_name=self.name, field_name='import_file_path', expected_type=str)

        # 2. 标准化 + 有效性校验
        import_file_path_obj = Path(import_file_path)
        if not import_file_path_obj.exists():
            raise StateFieldError(node_name=self.name, field_name='import_file_path',
                                  expected_type=str, message="解析文件的路径不存在")

        # 3. 输出目录（state 里没给时兜底用文件所在目录）
        file_dir = state.get('file_dir', '')
        if not file_dir:
            file_dir = import_file_path_obj.parent

        file_dir_obj = Path(file_dir)
        if not file_dir_obj.exists():
            file_dir_obj.mkdir(parents=True, exist_ok=True)
        return import_file_path_obj, file_dir_obj


if __name__ == '__main__':
    setup_logging()
    parse_node = ParseToMdNode()
    init_state = {
        "import_file_path": r"<PROJECT_ROOT>\knowledge\processor\import_processor\temp_dir\万用表的使用.xlsx",
        "file_dir": r"<PROJECT_ROOT>\knowledge\processor\import_processor\temp_dir"
    }
    result = parse_node.process(init_state)

    import json

    print(json.dumps(result, ensure_ascii=False, indent=4))
