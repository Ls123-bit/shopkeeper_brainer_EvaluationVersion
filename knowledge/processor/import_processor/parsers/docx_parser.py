"""
Word (.docx) 解析器

转换规则：
1. 段落: Heading 1~6 / 标题 1~6 样式 -> 对应级别的 # 标题；List 样式 -> 无序列表；其余 -> 普通文本
2. 表格: 第一行作表头转 Markdown 表格；跨行合并单元格的值复制到每一行（切片后每行自包含），
   同一行内跨列合并仅首格保留
3. 图片: 提取 run 中的内嵌图片存入 images/，在对应段落后面追加图片引用
   （下游 md_to_img_node 会自动做 VL 总结 + 上传 MinIO）
"""

import re
from pathlib import Path
from typing import List

from docx import Document
from docx.document import Document as _Document  # 仅用于类型判断
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from knowledge.processor.import_processor.exceptions import DocumentParseError
from knowledge.processor.import_processor.parsers.base import DocumentParser, ParseResult
from knowledge.processor.import_processor.parsers.md_utils import table_to_md, trim_blank_edges

# 匹配标题样式名（兼容中文 Word 的「标题 1」和英文的「Heading 1」）
_HEADING_PATTERN = re.compile(r"^(?:Heading|标题)\s*(\d)$", re.IGNORECASE)
# 匹配无序列表样式
_BULLET_PATTERN = re.compile(r"List\s*Bullet|列表?\s*项目符号", re.IGNORECASE)


class DocxParser(DocumentParser):
    name = "docx_parser"
    supported_extensions = {".docx"}

    def parse(self, file_path: Path, output_dir: Path) -> ParseResult:
        # 1. 准备产物目录
        out_dir, images_dir = self._prepare_output_dir(file_path, output_dir)
        used_names = set()

        # 2. 打开文档（损坏文件在这里抛异常，统一包装成 DocumentParseError）
        try:
            doc = Document(str(file_path))
        except Exception as e:
            raise DocumentParseError(message=f"docx 打开失败: {e}",
                                     node_name=self.name, cause=e) from e

        # 3. 按文档顺序遍历段落和表格
        md_parts: List[str] = []
        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph):
                md_parts.extend(self._paragraph_to_md(block, doc, images_dir, used_names))
            elif isinstance(block, Table):
                table_md = self._table_to_md(block)
                if table_md:
                    md_parts.append(table_md)

        # 4. 拼接落盘（空文档也要产出空 md，保持下游流程可走）
        md_content = "\n\n".join(part for part in md_parts if part)
        md_path = self._write_md(out_dir, file_path, md_content)

        self.logger.info(f"docx 解析完成: {len(md_parts)} 个内容块")
        return ParseResult(md_path=md_path, parser_name=self.name)

    # ==================== 段落 ====================

    def _paragraph_to_md(self, paragraph: Paragraph, doc: _Document,
                         images_dir: Path, used_names: set) -> List[str]:
        """单个段落 -> md 行列表（正文一行 + 可能的图片引用若干行）"""
        parts: List[str] = []
        text = self._paragraph_text(paragraph).strip()

        # 1. 段落正文
        if text:
            style_name = paragraph.style.name if paragraph.style is not None else ""
            heading_match = _HEADING_PATTERN.match(style_name or "")
            if heading_match:
                # 标题样式 -> 对应级别的 # 标题
                level = min(int(heading_match.group(1)), 6)
                parts.append(f"{'#' * level} {text}")
            elif _BULLET_PATTERN.search(style_name or ""):
                # 列表样式 -> 无序列表项
                parts.append(f"- {text}")
            else:
                parts.append(text)

        # 2. 段落里的内嵌图片（放在正文后面，紧贴上下文方便 VL 总结）
        for image_ref in self._extract_run_images(paragraph, doc, images_dir, used_names):
            parts.append(f"![]({image_ref})")

        return parts

    def _paragraph_text(self, paragraph: Paragraph) -> str:
        """
        取段落文本（python-docx 的 .text 在部分版本不含超链接文字，做一次兜底拼接）
        """
        text = paragraph.text
        if text and text.strip():
            return text
        # 兜底: 拼接超链接文字
        try:
            link_text = "".join(link.text for link in paragraph.hyperlinks)
            return link_text or text or ""
        except AttributeError:
            return text or ""

    def _extract_run_images(self, paragraph: Paragraph, doc: _Document,
                            images_dir: Path, used_names: set) -> List[str]:
        """
        扫描段落所有 run，提取内嵌图片（w:drawing/a:blip -> r:embed 关系ID -> 图片部件）

        Returns:
            List[str]: 图片引用名列表（images/img_001.png）
        """
        refs: List[str] = []
        for run in paragraph.runs:
            # 1. 找 run 里的 blip 节点（图片的引用入口）
            blips = run._element.findall(f".//{qn('a:blip')}")
            for blip in blips:
                # 2. 拿关系ID并找到对应的图片部件
                rid = blip.get(qn("r:embed"))
                if not rid:
                    continue
                part = doc.part.related_parts.get(rid)
                if part is None:
                    self.logger.warning(f"图片关系 {rid} 找不到对应部件，跳过")
                    continue
                # 3. 落盘并登记引用名
                ext = Path(str(part.partname)).suffix or ".png"
                ref = self._save_image(images_dir, part.blob, ext, used_names)
                refs.append(ref)
        return refs

    # ==================== 表格 ====================

    def _table_to_md(self, table: Table) -> str:
        """
        表格 -> Markdown 表格

        合并单元格策略（设计定稿）:
        - 跨行合并（竖着罩住多行）: row.cells 会重复返回同一个单元格 -> 值自然复制到每行
        - 同一行内跨列合并: 同一 tc 对象出现多次 -> 仅首格保留，其余补空串
        """
        grid: List[List[str]] = []
        for row in table.rows:
            cells: List[str] = []
            seen_tc_ids = set()  # 本行内已出现过的 tc 元素（列合并的识别依据）
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in seen_tc_ids:
                    cells.append("")  # 列合并的非首格
                else:
                    seen_tc_ids.add(tc_id)
                    cells.append(cell.text)
            grid.append(cells)

        # 去掉全空的行列，补齐行宽
        grid = trim_blank_edges(grid)
        if not grid:
            return ""

        header, data_rows = grid[0], grid[1:]
        return table_to_md(header, data_rows)
