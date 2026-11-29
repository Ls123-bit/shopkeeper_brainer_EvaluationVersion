"""
md_utils 纯函数测试：表格转 Markdown、转义、裁剪
"""
from knowledge.processor.import_processor.parsers.md_utils import (
    escape_cell,
    table_to_md,
    trim_blank_edges,
)


class TestEscapeCell:
    def test_none_becomes_empty(self):
        assert escape_cell(None) == ""

    def test_pipe_is_escaped(self):
        assert escape_cell("a|b") == "a\\|b"

    def test_newline_collapsed(self):
        assert escape_cell("第一行\n第二行") == "第一行 第二行"

    def test_strip(self):
        assert escape_cell("  x  ") == "x"


class TestTableToMd:
    def test_basic_table(self):
        md = table_to_md(["参数", "数值"], [["量程", "0-600V"]])
        lines = md.split("\n")
        assert lines[0] == "| 参数 | 数值 |"
        assert lines[1] == "| --- | --- |"
        assert lines[2] == "| 量程 | 0-600V |"

    def test_empty_data_rows(self):
        md = table_to_md(["表头"], [])
        assert len(md.split("\n")) == 2  # 只有表头和分隔行


class TestTrimBlankEdges:
    def test_trim_trailing_blank_rows(self):
        grid = [["a", "b"], ["1", "2"], [None, ""], [None, None]]
        trimmed = trim_blank_edges(grid)
        assert len(trimmed) == 2
        assert trimmed[1] == ["1", "2"]

    def test_trim_trailing_blank_cols(self):
        grid = [["a", "b", None], ["1", "2", None]]
        trimmed = trim_blank_edges(grid)
        assert all(len(row) == 2 for row in trimmed)

    def test_rows_padded_to_same_width(self):
        grid = [["a", "b"], ["1"]]
        trimmed = trim_blank_edges(grid)
        assert trimmed[1] == ["1", ""]

    def test_all_blank_returns_empty(self):
        assert trim_blank_edges([[None, ""], [None, None]]) == []

    def test_empty_grid(self):
        assert trim_blank_edges([]) == []
