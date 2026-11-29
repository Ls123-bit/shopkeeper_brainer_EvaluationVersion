from pathlib import Path
from knowledge.processor.import_processor.base import BaseNode, setup_logging, T
from knowledge.processor.import_processor.state import ImportGraphState
from knowledge.processor.import_processor.exceptions import StateFieldError, UnsupportedFormatError
from knowledge.processor.import_processor.parsers.factory import get_parser_factory


class EntryNode(BaseNode):
    name = "entry_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        根据上传文件的后缀 修改state中 is_md_read_enabled  is_pdf_read_enabled（如果上传的文件的后缀是pdf就设为true）
        Args:
            state:

        Returns:

        """

        # 1. 获取上文的文件
        import_file_path = state.get('import_file_path', '')
        file_dir = state.get('file_dir', '')   #经过entry_node 可能直接到md node里面去 可以选择带目录（带中间产物） 实际不带也没关系 因为只要有md path即可

        # 2. 判断
        if not import_file_path:
            raise StateFieldError(node_name=self.name, field_name='import_file_path', expected_type=str)
        if not file_dir:
            raise StateFieldError(node_name=self.name, field_name='file_dir', expected_type=str)

        # 3. Path标准化
        import_file_path_obj = Path(import_file_path)
        file_dir_obj = Path(file_dir)

        # 4. 判读
        if not import_file_path_obj.exists():#连路径都没有 所有的节点都没办法往下走了 直接raise出去
            raise StateFieldError(node_name=self.name, field_name='import_file_path_obj', expected_type=Path)
        if not file_dir_obj.exists():
            raise StateFieldError(node_name=self.name, field_name='file_dir_obj', expected_type=Path)

        # 5. 按后缀三路由（pdf / md / 其它受支持的多格式）
        suffix = import_file_path_obj.suffix.lower()
        parser_factory = get_parser_factory()
        if suffix == '.pdf':
            state['is_pdf_read_enabled'] = True
            state['pdf_path'] = str(import_file_path_obj)
        elif suffix == '.md':
            state['is_md_read_enabled'] = True
            state['md_path'] = str(import_file_path_obj)
        elif parser_factory.is_supported(suffix):
            # 多格式走 parse_to_md_node（DocumentParserFactory 内部再按后缀选解析器）
            state['is_parse_enabled'] = True
        else:
            self.logger.error(f"该文件后缀格式{suffix}不支持")
            raise UnsupportedFormatError(ext=suffix,
                                         supported=parser_factory.supported_extensions(),
                                         node_name=self.name)

        # 6. 获取上传文件的标题，更新到state中
        state['file_title'] = import_file_path_obj.stem

        # 7. 返回state
        return state


if __name__ == '__main__':
    entry_node = EntryNode()
    init_state = {
        # "import_file_path": r"<PROJECT_ROOT>\knowledge\processor\import_processor\temp_dir\万用表的使用.pdf",
        "import_file_path": r"<PROJECT_ROOT>\knowledge\processor\import_processor\temp_dir\万用表的使用\hybrid_auto\万用表的使用.md",
        "file_dir": r"<PROJECT_ROOT>\knowledge\processor\import_processor\temp_dir"
    }
    result = entry_node.process(init_state)

    import json

    print(json.dumps(result, ensure_ascii=False, indent=4))
