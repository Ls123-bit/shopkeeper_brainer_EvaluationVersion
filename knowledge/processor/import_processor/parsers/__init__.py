"""
多格式文档解析器包

对外暴露:
- DocumentParser / ParseResult: 抽象基类与解析结果（base.py）
- DocumentParserFactory / get_parser_factory: 工厂（factory.py）
"""

from knowledge.processor.import_processor.parsers.base import DocumentParser, ParseResult
from knowledge.processor.import_processor.parsers.factory import (
    DocumentParserFactory,
    get_parser_factory,
)

__all__ = ["DocumentParser", "ParseResult", "DocumentParserFactory", "get_parser_factory"]
