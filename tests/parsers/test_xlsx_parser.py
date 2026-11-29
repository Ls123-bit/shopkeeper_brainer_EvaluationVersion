"""
XlsxParser 测试：sheet 小节 / 大表分块 / 合并单元格 / 隐藏 sheet
"""
from knowledge.processor.import_processor.parsers.xlsx_parser import XlsxParser


class TestXlsxParser:
    def test_output_dir_convention(self, sample_xlsx, tmp_path):
        result = XlsxParser().parse(sample_xlsx, tmp_path)
        assert result.md_path == tmp_path / "价格表_parsed" / "价格表.md"
        assert result.md_path.exists()

    def test_sheet_sections(self, sample_xlsx, tmp_path):
        md = XlsxParser().parse(sample_xlsx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "# 价格表" in md
        assert "## 规格" in md
        assert "## 说明" in md

    def test_hidden_sheet_skipped(self, sample_xlsx, tmp_path):
        """隐藏 sheet 不解析，且记一条 warning"""
        result = XlsxParser().parse(sample_xlsx, tmp_path)
        md = result.md_path.read_text(encoding="utf-8")
        assert "内部计算" not in md
        assert any("隐藏" in w for w in result.warnings)

    def test_big_sheet_split_into_blocks(self, sample_xlsx, tmp_path):
        """60 行数据 -> 分成两块，块标题带 Excel 实际行号"""
        md = XlsxParser().parse(sample_xlsx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "### 规格（第 2~51 行）" in md
        assert "### 规格（第 52~61 行）" in md

    def test_header_repeated_in_each_block(self, sample_xlsx, tmp_path):
        """每个分块都以完整表头开头"""
        md = XlsxParser().parse(sample_xlsx, tmp_path).md_path.read_text(encoding="utf-8")
        # 表头出现了两次（两个分块各一次）
        assert md.count("| 参数 | 数值 |") == 2

    def test_vertical_merged_value_repeated(self, sample_xlsx, tmp_path):
        """A2:A3 合并 -> 两行的首列都有「公共参数」"""
        md = XlsxParser().parse(sample_xlsx, tmp_path).md_path.read_text(encoding="utf-8")
        assert md.count("公共参数") == 2

    def test_normal_sheet_single_table(self, sample_xlsx, tmp_path):
        """小 sheet（说明）不分块，直接单表格"""
        md = XlsxParser().parse(sample_xlsx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "| 条目 | 内容 |" in md
        assert "| 保修 | 两年 |" in md
