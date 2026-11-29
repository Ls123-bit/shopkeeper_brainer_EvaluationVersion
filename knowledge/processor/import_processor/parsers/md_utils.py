"""
Markdown 生成的小工具集

各解析器共用的表格转 Markdown、文本清洗等纯函数
"""

from typing import List, Sequence


def escape_cell(text) -> str:
    """
    转义表格单元格文本，保证不破坏 Markdown 表格结构：
    1. 竖线 | 是表格列分隔符，必须转义
    2. 换行压成空格（md 表格单元格不允许换行）
    """
    if text is None:
        return ""
    return str(text).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def table_to_md(header_row: Sequence, data_rows: List[Sequence]) -> str:
    """
    把「表头 + 数据行」渲染成 Markdown 表格

    Args:
        header_row: 表头（一行，每个元素一个单元格）
        data_rows:  数据行列表

    Returns:
        str: Markdown 表格文本（不含首尾空行）
    """
    lines = []
    lines.append("| " + " | ".join(escape_cell(c) for c in header_row) + " |")
    lines.append("| " + " | ".join(["---"] * len(header_row)) + " |")
    for row in data_rows:
        lines.append("| " + " | ".join(escape_cell(c) for c in row) + " |")
    return "\n".join(lines)


def _is_blank(value) -> bool:
    """单元格是否为空（None 或纯空白）"""
    return value is None or str(value).strip() == ""


def trim_blank_edges(grid: List[List]) -> List[List]:
    """
    裁掉二维表格首尾的全空行和尾部全空列，并补齐每行长度

    Args:
        grid: 行的列表，每行是单元格列表

    Returns:
        裁剪后的新表格（不修改原数据）
    """
    if not grid:
        return []

    def row_is_blank(row) -> bool:
        return all(_is_blank(c) for c in row)

    # 1. 裁首尾空行
    start, end = 0, len(grid)
    while start < end and row_is_blank(grid[start]):
        start += 1
    while end > start and row_is_blank(grid[end - 1]):
        end -= 1
    grid = grid[start:end]
    if not grid:
        return []

    # 2. 裁尾部空列：从右往左找最后一个被使用的列
    width = max(len(row) for row in grid)
    last_used_col = -1
    for col_idx in range(width):
        for row in grid:
            if col_idx < len(row) and not _is_blank(row[col_idx]):
                last_used_col = col_idx
    grid = [row[: last_used_col + 1] for row in grid]

    # 3. 补齐每行长度一致（短的补空串），保证表格渲染不串列
    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]
    return grid
