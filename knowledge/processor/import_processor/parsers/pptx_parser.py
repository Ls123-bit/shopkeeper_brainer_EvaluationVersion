"""
PowerPoint (.pptx) 解析器

转换规则：
1. 每个 slide 一个小节: 有标题形状用标题做 ## 标题，没有用「## 第 N 页」
2. 形状递归遍历（组合形状 GroupShape 内部也要挖）:
   - 文本框 -> 段落文本
   - 表格   -> Markdown 表格（合并单元格策略同 docx）
   - 图片   -> 提取 blob 存 images/ 并按位置嵌入
3. 演讲者备注: 追加到对应 slide 小节末尾（> 引用块形式）
"""

import io
from pathlib import Path
from typing import Iterator, List

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.shapes.autoshape import Shape
from pptx.shapes.base import BaseShape
from pptx.shapes.group import GroupShape
from pptx.shapes.picture import Picture
from pptx.table import Table as PptxTable

from knowledge.processor.import_processor.exceptions import DocumentParseError
from knowledge.processor.import_processor.parsers.base import DocumentParser, ParseResult
from knowledge.processor.import_processor.parsers.md_utils import table_to_md


class PptxParser(DocumentParser):
    name = "pptx_parser"
    supported_extensions = {".pptx"}

    def parse(self, file_path: Path, output_dir: Path) -> ParseResult:
        # 1. 准备产物目录
        out_dir, images_dir = self._prepare_output_dir(file_path, output_dir)
        used_names = set()

        # 2. 打开演示文稿
        try:
            prs = Presentation(str(file_path))
        except Exception as e:
            raise DocumentParseError(message=f"pptx 打开失败: {e}",
                                     node_name=self.name, cause=e) from e

        # 3. 逐个 slide 转小节
        md_parts: List[str] = []
        for slide_idx, slide in enumerate(prs.slides, start=1):
            slide_md = self._slide_to_md(slide, slide_idx, images_dir, used_names)
            if slide_md:
                md_parts.append(slide_md)

        # 4. 拼接落盘
        md_content = "\n\n".join(md_parts)
        md_path = self._write_md(out_dir, file_path, md_content)

        self.logger.info(f"pptx 解析完成: {len(md_parts)} 页有效内容")
        return ParseResult(md_path=md_path, parser_name=self.name)

    # ==================== 单个 slide ====================

    def _slide_to_md(self, slide, slide_idx: int,
                     images_dir: Path, used_names: set) -> str:
        """单个 slide -> 「## 标题 + 内容 + 备注」"""
        parts: List[str] = []

        # 1. slide 标题（标题形状有文字才用它，否则用页码兜底）
        title_text = ""
        try:
            if slide.shapes.title is not None:
                title_text = slide.shapes.title.text.strip()
        except Exception:
            title_text = ""
        heading = title_text if title_text else f"第 {slide_idx} 页"
        parts.append(f"## {heading}")

        # 2. 递归遍历形状（跳过标题形状，内容已经在标题里了）
        for shape in self._iter_shapes(slide.shapes):
            if shape is slide.shapes.title:
                continue
            parts.extend(self._shape_to_md(shape, images_dir, used_names))

        # 3. 演讲者备注追加到小节末尾
        notes_text = self._get_notes(slide)
        if notes_text:
            note_lines = "\n".join(f"> {line}" for line in notes_text.split("\n") if line.strip())
            parts.append(f"**演讲者备注：**\n\n{note_lines}")

        # 4. 只有标题没有内容也保留（标题本身也是信息）
        return "\n\n".join(parts)

    def _iter_shapes(self, shapes) -> Iterator[BaseShape]:
        """递归展开组合形状（GroupShape 内部还有子形状）"""
        for shape in shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from self._iter_shapes(shape.shapes)
            else:
                yield shape

    def _shape_to_md(self, shape: BaseShape, images_dir: Path, used_names: set) -> List[str]:
        """单个形状 -> md 行列表（按类型分派）"""
        # 1. 图片
        if isinstance(shape, Picture):
            return self._picture_to_md(shape, images_dir, used_names)

        # 2. 表格
        if shape.has_table:
            table_md = self._table_to_md(shape.table)
            return [table_md] if table_md else []

        # 3. 文本框/自选图形（有文字就输出）
        if isinstance(shape, Shape) and shape.has_text_frame:
            lines = [p.text.strip() for p in shape.text_frame.paragraphs]
            return [line for line in lines if line]

        return []

    def _picture_to_md(self, picture: Picture, images_dir: Path, used_names: set) -> List[str]:
        """提取图片 blob -> images/，返回引用行"""
        try:
            image = picture.image
            ref = self._save_image(images_dir, image.blob, image.ext, used_names)
            return [f"![]({ref})"]
        except Exception as e:
            self.logger.warning(f"图片提取失败，跳过: {e}")
            return []

    def _table_to_md(self, table: PptxTable) -> str:
        """pptx 表格 -> Markdown 表格（python-pptx 的 cell.text 已含合并单元格展开）"""
        grid: List[List[str]] = []
        for row in table.rows:
            grid.append([cell.text for cell in row.cells])
        if not grid:
            return ""
        header, data_rows = grid[0], grid[1:]
        return table_to_md(header, data_rows)

    def _get_notes(self, slide) -> str:
        """取演讲者备注（没有 notes_slide 时安全返回空串）"""
        try:
            if slide.has_notes_slide:
                return slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            pass
        return ""
