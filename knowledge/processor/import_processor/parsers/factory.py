"""
文档解析器工厂

根据文件扩展名自动选择解析器（工厂模式）：
1. 启动时把所有内置解析器按 supported_extensions 注册进注册表
2. get_parser(ext) 查注册表返回解析器实例
3. 未命中抛 UnsupportedFormatError（旧格式 .doc/.xls/.ppt 也在这个错误路径上给用户提示）

新增格式只需要两步：
1. 写一个继承 DocumentParser 的解析器
2. 把它追加到本文件的 _PARSERS 清单里
"""

from typing import Dict, List, Optional, Set, Type

from knowledge.processor.import_processor.exceptions import UnsupportedFormatError
from knowledge.processor.import_processor.parsers.base import DocumentParser
from knowledge.processor.import_processor.parsers.docx_parser import DocxParser
from knowledge.processor.import_processor.parsers.xlsx_parser import XlsxParser
from knowledge.processor.import_processor.parsers.pptx_parser import PptxParser
from knowledge.processor.import_processor.parsers.txt_parser import TxtParser
from knowledge.processor.import_processor.parsers.html_parser import HtmlParser
from knowledge.processor.import_processor.parsers.image_parser import ImageParser

# 内置解析器清单（新增格式在这里追加一行即可）
_PARSERS: List[Type[DocumentParser]] = [
    DocxParser,
    XlsxParser,
    PptxParser,
    TxtParser,
    HtmlParser,
    ImageParser,
]


class DocumentParserFactory:
    """
    解析器工厂：后缀 -> 解析器实例
    """

    def __init__(self):
        self.logger = None  # 工厂本身不刷屏，日志交给解析器
        # 注册表: 后缀(小写) -> 解析器类
        self._registry: Dict[str, Type[DocumentParser]] = {}
        for parser_cls in _PARSERS:
            for ext in parser_cls.supported_extensions:
                ext_lower = ext.lower()
                if ext_lower in self._registry:
                    raise ValueError(f"后缀 {ext_lower} 被重复注册: "
                                     f"{self._registry[ext_lower].__name__} 与 {parser_cls.__name__}")
                self._registry[ext_lower] = parser_cls

    def get_parser(self, ext: str) -> DocumentParser:
        """
        按后缀取解析器实例

        Args:
            ext: 文件后缀（如 ".docx"，大小写不敏感）

        Raises:
            UnsupportedFormatError: 后缀未注册
        """
        ext_lower = (ext or "").lower()
        parser_cls = self._registry.get(ext_lower)
        if parser_cls is None:
            raise UnsupportedFormatError(ext=ext_lower, supported=set(self._registry))
        return parser_cls()

    def is_supported(self, ext: str) -> bool:
        """后缀是否在注册表中（上传接口前置校验用）"""
        return (ext or "").lower() in self._registry

    def supported_extensions(self) -> Set[str]:
        """当前支持的全部后缀"""
        return set(self._registry)


# ==================== 全局单例 ====================
_factory: Optional[DocumentParserFactory] = None


def get_parser_factory() -> DocumentParserFactory:
    """
    获取工厂单例（entry_node 路由、upload_service 校验共用一份注册表）
    """
    global _factory
    if _factory is None:
        _factory = DocumentParserFactory()
    return _factory
