"""
TXT (.txt) 解析器

转换规则：
1. 编码探测 try 链: utf-8 -> gb18030 -> latin-1（latin-1 任何字节序列都能解，做兜底，永不失败）
2. 中文场景 gb18030 覆盖 GBK/GB2312 的全部字符
3. 内容原样保留（统一换行符为 \n），不做多余加工
"""

from pathlib import Path

from knowledge.processor.import_processor.exceptions import DocumentParseError
from knowledge.processor.import_processor.parsers.base import DocumentParser, ParseResult

# 编码 try 链：按顺序尝试，全部失败时 latin-1 兜底（理论上不会走到那一步的异常）
_ENCODING_CHAIN = ["utf-8", "gb18030", "latin-1"]


class TxtParser(DocumentParser):
    name = "txt_parser"
    supported_extensions = {".txt"}

    def parse(self, file_path: Path, output_dir: Path) -> ParseResult:
        # 1. 准备产物目录
        out_dir, _images_dir = self._prepare_output_dir(file_path, output_dir)

        # 2. 按 try 链读出文本
        text, used_encoding, warnings = self._read_text(file_path)

        # 3. 统一换行符 -> \n，保证下游切分行为一致
        md_content = text.replace("\r\n", "\n").replace("\r", "\n")
        md_path = self._write_md(out_dir, file_path, md_content)

        self.logger.info(f"txt 解析完成: 编码 {used_encoding}, {len(md_content)} 字符")
        return ParseResult(md_path=md_path, parser_name=self.name, warnings=warnings)

    def _read_text(self, file_path: Path):
        """
        按编码 try 链读取文件

        Returns:
            (文本内容, 命中的编码, 警告列表)
        """
        raw = file_path.read_bytes()
        warnings = []
        for encoding in _ENCODING_CHAIN:
            try:
                return raw.decode(encoding), encoding, warnings
            except UnicodeDecodeError:
                self.logger.info(f"{encoding} 解码失败，尝试下一个编码")
        # 理论上到不了这里（latin-1 兜底），防御性处理
        warnings.append("所有编码均解码失败，按 utf-8 忽略错误读取")
        return raw.decode("utf-8", errors="ignore"), "utf-8(ignore)", warnings
