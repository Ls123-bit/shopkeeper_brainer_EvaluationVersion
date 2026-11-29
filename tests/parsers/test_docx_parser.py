"""
DocxParser 测试：标题/列表/表格合并/图片提取/产物目录约定
"""
from knowledge.processor.import_processor.parsers.docx_parser import DocxParser


class TestDocxParser:
    def test_output_dir_convention(self, sample_docx, tmp_path):
        """产物约定: {output_dir}/{stem}_parsed/{stem}.md"""
        result = DocxParser().parse(sample_docx, tmp_path)
        expected_md = tmp_path / "产品手册_parsed" / "产品手册.md"
        assert result.md_path == expected_md
        assert result.md_path.exists()
        assert result.parser_name == "docx_parser"

    def test_headings_mapped(self, sample_docx, tmp_path):
        md = DocxParser().parse(sample_docx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "# 系统概述" in md
        assert "## 操作步骤" in md

    def test_paragraphs_kept(self, sample_docx, tmp_path):
        md = DocxParser().parse(sample_docx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "本产品用于测量电压与电流。" in md

    def test_bullet_list(self, sample_docx, tmp_path):
        md = DocxParser().parse(sample_docx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "- 第一步打开电源。" in md

    def test_table_as_md(self, sample_docx, tmp_path):
        md = DocxParser().parse(sample_docx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "| 参数 | 数值 |" in md
        assert "| 量程 | 0-600V |" in md

    def test_vertical_merged_value_repeated(self, sample_docx, tmp_path):
        """跨行合并（量程 罩住两行）: 值要复制到每一行，保证切片自包含"""
        md = DocxParser().parse(sample_docx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "| 量程 | 0-10A |" in md  # 第3行的合并列也有"量程"

    def test_image_extracted(self, sample_docx, tmp_path):
        """图片落盘到 images/ 且 md 里有相对引用"""
        result = DocxParser().parse(sample_docx, tmp_path)
        md = result.md_path.read_text(encoding="utf-8")
        images_dir = result.md_path.parent / "images"
        saved = list(images_dir.iterdir())
        assert len(saved) == 1
        assert f"![](images/{saved[0].name})" in md

    def test_warnings_empty_for_normal_doc(self, sample_docx, tmp_path):
        result = DocxParser().parse(sample_docx, tmp_path)
        assert result.warnings == []
