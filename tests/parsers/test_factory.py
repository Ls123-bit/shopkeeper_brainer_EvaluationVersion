"""
DocumentParserFactory 的注册与路由测试
"""
import pytest

from knowledge.processor.import_processor.exceptions import UnsupportedFormatError
from knowledge.processor.import_processor.parsers.factory import (
    DocumentParserFactory,
    get_parser_factory,
)
from knowledge.processor.import_processor.parsers.docx_parser import DocxParser
from knowledge.processor.import_processor.parsers.xlsx_parser import XlsxParser
from knowledge.processor.import_processor.parsers.pptx_parser import PptxParser
from knowledge.processor.import_processor.parsers.txt_parser import TxtParser
from knowledge.processor.import_processor.parsers.html_parser import HtmlParser


class TestFactoryRouting:
    """后缀 -> 解析器的路由规则"""

    def test_docx_maps_to_docx_parser(self):
        assert isinstance(get_parser_factory().get_parser(".docx"), DocxParser)

    def test_xlsx_maps_to_xlsx_parser(self):
        assert isinstance(get_parser_factory().get_parser(".xlsx"), XlsxParser)

    def test_pptx_maps_to_pptx_parser(self):
        assert isinstance(get_parser_factory().get_parser(".pptx"), PptxParser)

    def test_txt_maps_to_txt_parser(self):
        assert isinstance(get_parser_factory().get_parser(".txt"), TxtParser)

    def test_html_and_htm_map_to_html_parser(self):
        factory = get_parser_factory()
        assert isinstance(factory.get_parser(".html"), HtmlParser)
        assert isinstance(factory.get_parser(".htm"), HtmlParser)

    def test_uppercase_suffix_also_routes(self):
        """后缀大小写不敏感"""
        assert isinstance(get_parser_factory().get_parser(".DOCX"), DocxParser)

    def test_unsupported_suffix_raises(self):
        with pytest.raises(UnsupportedFormatError):
            get_parser_factory().get_parser(".xyz")

    def test_legacy_doc_has_resave_hint(self):
        """旧格式 .doc 的报错信息要提示用户另存为新格式"""
        with pytest.raises(UnsupportedFormatError) as exc_info:
            get_parser_factory().get_parser(".doc")
        assert "另存" in str(exc_info.value)

    def test_is_supported(self):
        factory = get_parser_factory()
        assert factory.is_supported(".docx")
        assert not factory.is_supported(".doc")
        assert not factory.is_supported(".xls")
        assert not factory.is_supported(".ppt")

    def test_supported_extensions_contains_all_five_formats(self):
        exts = get_parser_factory().supported_extensions()
        assert {".docx", ".xlsx", ".pptx", ".txt", ".html", ".htm"} <= exts

    def test_singleton(self):
        assert get_parser_factory() is get_parser_factory()
