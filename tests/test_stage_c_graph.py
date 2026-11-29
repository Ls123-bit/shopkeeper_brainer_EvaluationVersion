"""
Stage C 图接入冒烟测试：图编译 / 路由 / entry 三路由 / parse_to_md_node 状态映射

（不跑完整图——下游 embedding/milvus 需要真实服务，只在节点级验证新增链路）
"""
import pytest

from knowledge.processor.import_processor.main_graph import import_app, import_router
from knowledge.processor.import_processor.nodes.entry_node import EntryNode
from knowledge.processor.import_processor.nodes.parse_to_md_node import ParseToMdNode
from knowledge.processor.import_processor.state import create_default_state
from knowledge.processor.import_processor.exceptions import UnsupportedFormatError
from docx import Document


@pytest.fixture(scope="module")
def sample_docx(tmp_path_factory):
    path = tmp_path_factory.mktemp("stage_c") / "万用表的使用.docx"
    doc = Document()
    doc.add_heading("万用表的使用", level=1)
    doc.add_paragraph("测量前请先归零。")
    doc.save(str(path))
    return path


class TestGraphCompilation:
    def test_graph_compiles_with_new_node(self):
        """图能编译，且新节点已注册"""
        nodes = import_app.get_graph().nodes
        assert "parse_to_md_node" in nodes

    def test_router_three_way(self):
        assert import_router({"is_pdf_read_enabled": True}) == "pdf_to_md_node"
        assert import_router({"is_md_read_enabled": True}) == "md_to_img_node"
        assert import_router({"is_parse_enabled": True}) == "parse_to_md_node"
        assert import_router({}) == "__end__"

    def test_edges_registered(self):
        """parse_to_md_node 的出边指向 md_to_img_node"""
        graph = import_app.get_graph()
        target_node = graph.nodes["parse_to_md_node"]
        edge_targets = {edge.target for edge in graph.edges if edge.source == "parse_to_md_node"}
        assert "md_to_img_node" in edge_targets


class TestEntryRouting:
    def test_docx_enables_parse(self, sample_docx):
        """真实图里 state 从 GRAPH_DEFAULT_STATE 起步"""
        state = create_default_state(import_file_path=str(sample_docx),
                                     file_dir=str(sample_docx.parent))
        result = EntryNode().process(state)
        assert result["is_parse_enabled"] is True
        assert result["is_pdf_read_enabled"] is False
        assert result["is_md_read_enabled"] is False
        assert result["file_title"] == "万用表的使用"

    def test_legacy_doc_rejected(self, tmp_path):
        """旧格式 .doc 报 UnsupportedFormatError 并提示另存"""
        legacy = tmp_path / "旧文档.doc"
        legacy.write_bytes(b"fake")
        state = create_default_state(import_file_path=str(legacy), file_dir=str(tmp_path))
        with pytest.raises(UnsupportedFormatError) as exc_info:
            EntryNode().process(state)
        assert "另存" in str(exc_info.value)


class TestParseToMdNode:
    def test_docx_through_node(self, sample_docx):
        """state 进 -> 解析 -> md_path/parser_name 写回 state"""
        state = create_default_state(import_file_path=str(sample_docx),
                                     file_dir=str(sample_docx.parent))
        result = ParseToMdNode().process(state)
        assert result["parser_name"] == "docx_parser"
        assert (sample_docx.parent / "万用表的使用_parsed" / "万用表的使用.md").exists()
        assert result["md_path"].endswith("万用表的使用_parsed\\万用表的使用.md") or \
               result["md_path"].endswith("万用表的使用_parsed/万用表的使用.md")
