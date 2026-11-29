"""
烟囱测试：六种格式真实样例各自走一遍 ParseToMdNode，验证端到端产出
（节点级验证——完整图链路的 embedding/milvus 需要真实服务，不在单测范围）
"""
import io
from pathlib import Path

import pytest
from PIL import Image

from knowledge.processor.import_processor.nodes.parse_to_md_node import ParseToMdNode
from knowledge.processor.import_processor.state import create_default_state


def _run_parse(file_path, tmp_path):
    """构造默认 state 走一遍解析节点"""
    state = create_default_state(import_file_path=str(file_path), file_dir=str(tmp_path))
    return ParseToMdNode().process(state)


class TestSmokeAllFormats:
    def test_docx(self, sample_docx, tmp_path):
        result = _run_parse(sample_docx, tmp_path)
        assert result["parser_name"] == "docx_parser"
        assert result["md_path"] and Path(result["md_path"]).exists()

    def test_xlsx(self, sample_xlsx, tmp_path):
        result = _run_parse(sample_xlsx, tmp_path)
        assert result["parser_name"] == "xlsx_parser"
        assert Path(result["md_path"]).exists()

    def test_pptx(self, sample_pptx, tmp_path):
        result = _run_parse(sample_pptx, tmp_path)
        assert result["parser_name"] == "pptx_parser"
        assert Path(result["md_path"]).exists()

    def test_txt(self, sample_txt, tmp_path):
        result = _run_parse(sample_txt, tmp_path)
        assert result["parser_name"] == "txt_parser"
        assert "万用表使用说明" in Path(result["md_path"]).read_text(encoding="utf-8")

    def test_html(self, sample_html, tmp_path):
        result = _run_parse(sample_html, tmp_path)
        assert result["parser_name"] == "html_parser"
        assert Path(result["md_path"]).exists()

    def test_image_real_rapidocr(self, tmp_path):
        """扫描件图片: 用真实 RapidOCR 跑一张空白小图（模型随包内置，无网络依赖），
        验证引擎集成与产物约定；单测层已用 mock 覆盖打分/二级引擎/公式分支"""
        img = Image.new("RGB", (200, 120), (255, 255, 255))
        path = tmp_path / "扫描件.png"
        img.save(str(path))
        result = _run_parse(path, tmp_path)
        assert result["parser_name"] == "image_parser"
        md = Path(result["md_path"]).read_text(encoding="utf-8")
        assert "# 扫描件" in md
        assert "![](images/" in md
