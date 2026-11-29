"""
TxtParser / HtmlParser / PptxParser 测试
"""
from knowledge.processor.import_processor.parsers.html_parser import HtmlParser
from knowledge.processor.import_processor.parsers.pptx_parser import PptxParser
from knowledge.processor.import_processor.parsers.txt_parser import TxtParser


class TestTxtParser:
    def test_gb18030_decoded(self, sample_txt, tmp_path):
        """utf-8 必然失败 -> gb18030 命中"""
        result = TxtParser().parse(sample_txt, tmp_path)
        md = result.md_path.read_text(encoding="utf-8")
        assert "万用表使用说明" in md
        assert result.warnings == []

    def test_output_dir_convention(self, sample_txt, tmp_path):
        result = TxtParser().parse(sample_txt, tmp_path)
        assert result.md_path == tmp_path / "说明书_parsed" / "说明书.md"


class TestHtmlParser:
    def test_local_image_copied_and_rewritten(self, sample_html, tmp_path):
        """本地存在的相对路径图片: 拷进 images/ 并改写引用"""
        result = HtmlParser().parse(sample_html, tmp_path)
        md = result.md_path.read_text(encoding="utf-8")
        images_dir = result.md_path.parent / "images"
        saved = {p.name for p in images_dir.iterdir()}
        assert len(saved) >= 1
        # 引用被改写成 images/xxx.png（html2text 会保留 alt 文本，不写死空 alt）
        assert "(images/" in md
        # 原始相对路径不再出现
        assert "./figs/local.png" not in md

    def test_remote_url_kept(self, sample_html, tmp_path):
        """远程 URL 原样保留，不下载"""
        md = HtmlParser().parse(sample_html, tmp_path).md_path.read_text(encoding="utf-8")
        assert "https://example.com/remote.png" in md

    def test_data_uri_saved_as_file(self, sample_html, tmp_path):
        """data URI 解码落盘，md 里不再有巨型 base64"""
        result = HtmlParser().parse(sample_html, tmp_path)
        md = result.md_path.read_text(encoding="utf-8")
        assert "data:image" not in md
        # 本地图 + data URI 图 = 至少 2 张落盘
        images_dir = result.md_path.parent / "images"
        assert len(list(images_dir.iterdir())) == 2

    def test_script_removed(self, sample_html, tmp_path):
        md = HtmlParser().parse(sample_html, tmp_path).md_path.read_text(encoding="utf-8")
        assert "alert" not in md
        assert "应该被移除" not in md

    def test_content_converted(self, sample_html, tmp_path):
        md = HtmlParser().parse(sample_html, tmp_path).md_path.read_text(encoding="utf-8")
        assert "仪表介绍" in md
        assert "本仪表用于工业测量" in md


class TestPptxParser:
    def test_slide_title_heading(self, sample_pptx, tmp_path):
        md = PptxParser().parse(sample_pptx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "## 产品亮点" in md
        assert "## 总结" in md

    def test_text_extracted(self, sample_pptx, tmp_path):
        md = PptxParser().parse(sample_pptx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "高精度测量" in md
        assert "谢谢观看" in md

    def test_picture_extracted(self, sample_pptx, tmp_path, png_bytes):
        result = PptxParser().parse(sample_pptx, tmp_path)
        images_dir = result.md_path.parent / "images"
        saved = list(images_dir.iterdir())
        assert len(saved) == 1
        assert saved[0].read_bytes() == png_bytes
        md = result.md_path.read_text(encoding="utf-8")
        assert f"![](images/{saved[0].name})" in md

    def test_speaker_notes_appended(self, sample_pptx, tmp_path):
        """演讲者备注以引用块形式追加在 slide 小节末尾"""
        md = PptxParser().parse(sample_pptx, tmp_path).md_path.read_text(encoding="utf-8")
        assert "**演讲者备注：**" in md
        assert "> 记得强调保修政策" in md
