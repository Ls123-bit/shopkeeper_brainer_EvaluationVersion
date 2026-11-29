"""
Excel (.xlsx) 解析器

转换规则：
1. 工作簿标题: 用文件名做一级标题 # {stem}
2. 每个 sheet: ## {sheet名} 小节；隐藏 sheet 跳过（warning 提示）
3. 大 sheet 切分: 数据超过 EXCEL_MAX_TABLE_ROWS（默认50）行时，
   按「表头 + N 行」分块，块之间用 ### 小节标题衔接（行号用 Excel 实际行号）
4. 合并单元格: 跨行合并的值复制到每一行（切片后每行自包含，检索命中率最高）；
   同一行内跨列合并仅首格保留
5. 尾部空行/空列裁剪后再转 Markdown
"""

from pathlib import Path
from typing import List

from openpyxl import load_workbook
from openpyxl.worksheet.worksheet import Worksheet

from knowledge.processor.import_processor.config import get_config
from knowledge.processor.import_processor.exceptions import DocumentParseError
from knowledge.processor.import_processor.parsers.base import DocumentParser, ParseResult
from knowledge.processor.import_processor.parsers.md_utils import table_to_md, trim_blank_edges


class XlsxParser(DocumentParser):
    name = "xlsx_parser"
    supported_extensions = {".xlsx"}

    def parse(self, file_path: Path, output_dir: Path) -> ParseResult:
        # 1. 准备产物目录（xlsx 没有图片，images/ 目录保持约定统一，留空即可）
        out_dir, _images_dir = self._prepare_output_dir(file_path, output_dir)

        # 2. 打开工作簿（data_only=True: 公式单元格取缓存的计算结果而不是公式本身）
        try:
            wb = load_workbook(str(file_path), data_only=True)
        except Exception as e:
            raise DocumentParseError(message=f"xlsx 打开失败: {e}",
                                     node_name=self.name, cause=e) from e

        result = ParseResult(md_path=out_dir / f"{file_path.stem}.md", parser_name=self.name)
        max_rows = get_config().excel_max_table_rows

        # 3. 逐个 sheet 转小节（隐藏 sheet 跳过）
        md_parts: List[str] = [f"# {file_path.stem}"]
        for ws in wb.worksheets:
            if ws.sheet_state != "visible":
                self.logger.warning(f"隐藏 sheet 跳过: {ws.title}")
                result.add_warning(f"隐藏 sheet 已跳过: {ws.title}")
                continue
            sheet_md = self._sheet_to_md(ws, max_rows)
            if sheet_md:
                md_parts.append(sheet_md)

        # 4. 拼接落盘
        md_content = "\n\n".join(md_parts)
        md_path = self._write_md(out_dir, file_path, md_content)
        result.md_path = md_path

        self.logger.info(f"xlsx 解析完成: {wb.sheetnames}")
        return result

    # ==================== 单个 sheet ====================

    def _sheet_to_md(self, ws: Worksheet, max_table_rows: int) -> str:
        """
        sheet -> 「## 标题 + 一个或多个表格块」

        大表切分时每个块带 ### 小节标题（标注 Excel 实际行号范围）
        """
        # 1. 读出整张表为二维网格（值全是 Python 原生类型）
        grid: List[List] = [list(row) for row in ws.iter_rows(values_only=True)]
        if not grid:
            return ""

        # 2. 应用合并单元格规则
        grid = self._apply_merges(ws, grid)

        # 3. 裁掉全空行列
        grid = trim_blank_edges(grid)
        if not grid:
            return ""

        header, data_rows = grid[0], grid[1:]

        # 4. 不超过阈值 -> 单表格块
        if len(data_rows) <= max_table_rows:
            return f"## {ws.title}\n\n{table_to_md(header, data_rows)}"

        # 5. 超过阈值 -> 按表头+N行分块，块间 ### 小节衔接
        blocks: List[str] = [f"## {ws.title}"]
        total = len(data_rows)
        for start in range(0, total, max_table_rows):
            chunk = data_rows[start: start + max_table_rows]
            # Excel 实际行号: 第1行是表头，数据从第2行开始
            excel_from, excel_to = start + 2, start + 1 + len(chunk)
            block_md = table_to_md(header, chunk)
            blocks.append(f"### {ws.title}（第 {excel_from}~{excel_to} 行）\n\n{block_md}")
        return "\n\n".join(blocks)

    # ==================== 合并单元格 ====================

    def _apply_merges(self, ws: Worksheet, grid: List[List]) -> List[List]:
        """
        把合并单元格按定稿规则展开到网格里:
        - 跨行合并: 值复制到范围中每一行的首列
        - 跨列合并（含混合）: 非首格填空串

        注意: iter_rows 返回的合并区域里只有左上角有值，其余是 None
        """
        # 1. 补齐网格宽度（openpyxl 行长可能不一致）
        width = max((len(row) for row in grid), default=0)
        for row in grid:
            row.extend([None] * (width - len(row)))

        # 2. 逐个合并区域展开
        for rng in ws.merged_cells.ranges:
            min_row, max_row = rng.min_row - 1, rng.max_row - 1   # 转 0 基
            min_col, max_col = rng.min_col - 1, rng.max_col - 1
            if max_row >= len(grid):
                continue  # 合并区域超出实际数据范围（空表尾部），跳过

            # 2.1 取左上角的值（可能是 None -> 空串）
            top_left = grid[min_row][min_col]
            top_left = "" if top_left is None else top_left

            # 2.2 范围内每行: 首列填值（跨行合并的"复制"），其余列填空串（跨列合并）
            for r in range(min_row, max_row + 1):
                grid[r][min_col] = top_left
                for c in range(min_col + 1, max_col + 1):
                    grid[r][c] = ""
        return grid
