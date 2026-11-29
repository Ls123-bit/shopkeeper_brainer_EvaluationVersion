"""
ImageParser 测试：OCR 链路编排（引擎全部 mock，不依赖真实 OCR 模型）
"""
import io
from pathlib import Path

import pytest
from PIL import Image

from knowledge.processor.import_processor.config import ImportConfig
from knowledge.processor.import_processor.exceptions import DocumentParseError
from knowledge.processor.import_processor.parsers import image_parser
from knowledge.processor.import_processor.parsers.image_parser import ImageParser
from knowledge.processor.import_processor.parsers.ocr.engine import OCREngine, OCRResult


def make_config(**overrides) -> ImportConfig:
    """构造测试配置（覆盖指定字段）"""
    cfg = ImportConfig()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


class FakeEngine(OCREngine):
    """可预设结果的假引擎（记录调用次数与输入）"""
    name = "fake_engine"

    def __init__(self, text: str, confidence: float):
        self.text = text
        self.confidence = confidence
        self.calls = 0

    def recognize(self, image_bytes: bytes) -> OCRResult:
        self.calls += 1
        return OCRResult(text=self.text, avg_confidence=self.confidence)


class FakeFormulaRecognizer:
    """可预设结果的假公式识别器"""
    name = "fake_formula"

    def __init__(self, should_trigger: bool, result):
        self.should_trigger = should_trigger
        self.result = result
        self.detect_called = False
        self.recognize_called = False

    def detect(self, ocr_text: str) -> bool:
        self.detect_called = True
        return self.should_trigger

    def recognize(self, image_bytes: bytes):
        self.recognize_called = True
        return self.result


def make_png(tmp_path, name="扫描件.png") -> Path:
    img = Image.new("RGB", (120, 80), (240, 240, 240))
    path = tmp_path / name
    img.save(str(path))
    return path


@pytest.fixture
def patch_config(monkeypatch):
    """替换 image_parser 模块里的 get_config，返回可配置的工厂函数"""
    def _patch(**overrides) -> ImportConfig:
        cfg = make_config(**overrides)
        monkeypatch.setattr(image_parser, "get_config", lambda: cfg)
        return cfg
    return _patch


class TestSingleFrame:
    def test_high_confidence_primary(self, patch_config, tmp_path):
        """主引擎高分: 直接采用结果，原图嵌入，二级引擎不参与"""
        patch_config(ocr_secondary_engine="off")
        primary = FakeEngine("电压测量结果 220V", 0.98)
        parser = ImageParser(primary_engine=primary)
        result = parser.parse(make_png(tmp_path), tmp_path)

        assert primary.calls == 1
        md = result.md_path.read_text(encoding="utf-8")
        assert "# 扫描件" in md
        assert "## OCR 识别结果" in md
        assert "电压测量结果 220V" in md
        # 原图嵌入 images/
        assert len(list((result.md_path.parent / "images").iterdir())) == 1
        assert result.warnings == []

    def test_low_confidence_without_secondary(self, patch_config, tmp_path):
        """低分且二级引擎 off: 保留主结果 + warning"""
        patch_config(ocr_secondary_engine="off", ocr_confidence_threshold=0.6)
        primary = FakeEngine("模糊文本", 0.3)
        result = ImageParser(primary_engine=primary).parse(make_png(tmp_path), tmp_path)

        assert primary.calls == 1
        assert any("低于阈值" in w and "无二级引擎" in w for w in result.warnings)
        md = result.md_path.read_text(encoding="utf-8")
        assert "模糊文本" in md

    def test_low_confidence_secondary_wins(self, patch_config, tmp_path):
        """低分且二级引擎得分更高: 采用二级结果"""
        patch_config(ocr_confidence_threshold=0.6)
        primary = FakeEngine("主引擎错误文本", 0.3)
        secondary = FakeEngine("二级引擎正确文本", 0.95)
        result = ImageParser(primary_engine=primary, secondary_engine=secondary).parse(
            make_png(tmp_path), tmp_path)

        assert secondary.calls == 1
        md = result.md_path.read_text(encoding="utf-8")
        assert "二级引擎正确文本" in md
        assert "主引擎错误文本" not in md
        assert any("对比择优" in w for w in result.warnings)

    def test_low_confidence_secondary_loses(self, patch_config, tmp_path):
        """二级引擎得分更低: 保留主结果"""
        patch_config(ocr_confidence_threshold=0.6)
        primary = FakeEngine("主引擎文本", 0.5)
        secondary = FakeEngine("二级引擎文本", 0.2)
        result = ImageParser(primary_engine=primary, secondary_engine=secondary).parse(
            make_png(tmp_path), tmp_path)

        assert "主引擎文本" in result.md_path.read_text(encoding="utf-8")

    def test_rule_correction_applied(self, patch_config, tmp_path):
        """规则纠错必跑: 字母间的 0 -> O"""
        patch_config(ocr_secondary_engine="off")
        primary = FakeEngine("x0y", 0.98)
        result = ImageParser(primary_engine=primary).parse(make_png(tmp_path), tmp_path)
        assert "xOy" in result.md_path.read_text(encoding="utf-8")


class TestFormula:
    def test_formula_success_replaces_text_and_skips_rules(self, patch_config, tmp_path):
        """公式识别成功: 整段文本替换 + 不跑规则纠错（防误伤 LaTeX）"""
        patch_config(ocr_secondary_engine="off", mathpix_api_key="id:key")
        primary = FakeEngine("∑f0x", 0.98)  # 若跑规则层会被改成 "∑fOx"
        formula = FakeFormulaRecognizer(should_trigger=True, result="$$\\sum f(x)$$")
        result = ImageParser(primary_engine=primary, formula_recognizer=formula).parse(
            make_png(tmp_path), tmp_path)

        assert formula.recognize_called
        md = result.md_path.read_text(encoding="utf-8")
        assert "$$\\sum f(x)$$" in md
        assert "∑fOx" not in md  # 证明规则层没跑

    def test_formula_not_triggered_keeps_ocr_text(self, patch_config, tmp_path):
        patch_config(ocr_secondary_engine="off")
        primary = FakeEngine("普通说明文字", 0.98)
        formula = FakeFormulaRecognizer(should_trigger=False, result="$$x$$")
        result = ImageParser(primary_engine=primary, formula_recognizer=formula).parse(
            make_png(tmp_path), tmp_path)

        assert formula.recognize_called is False
        assert "普通说明文字" in result.md_path.read_text(encoding="utf-8")

    def test_formula_failure_degrades_to_ocr(self, patch_config, tmp_path):
        """Mathpix 失败（返回 None）: 降级普通 OCR + warning"""
        patch_config(ocr_secondary_engine="off")
        primary = FakeEngine("公式区域文本", 0.98)
        formula = FakeFormulaRecognizer(should_trigger=True, result=None)
        result = ImageParser(primary_engine=primary, formula_recognizer=formula).parse(
            make_png(tmp_path), tmp_path)

        assert "公式区域文本" in result.md_path.read_text(encoding="utf-8")
        assert any("公式" in w for w in result.warnings)

    def test_no_key_no_formula_module(self, patch_config, tmp_path):
        """没配 MATHPIX_API_KEY: 公式模块不参与"""
        patch_config(ocr_secondary_engine="off", mathpix_api_key="")
        primary = FakeEngine("含∑符号文本", 0.98)
        parser = ImageParser(primary_engine=primary)
        result = parser.parse(make_png(tmp_path), tmp_path)
        assert "含∑符号文本" in result.md_path.read_text(encoding="utf-8")


class TestMultiFrame:
    def test_multiframe_tif_pages(self, patch_config, tmp_path):
        """两帧 TIFF -> 两个页小节，每页嵌图+文本，主引擎跑两次"""
        patch_config(ocr_secondary_engine="off")
        img1 = Image.new("RGB", (80, 60), (255, 0, 0))
        img2 = Image.new("RGB", (80, 60), (0, 255, 0))
        buf = io.BytesIO()
        img1.save(buf, format="TIFF", save_all=True, append_images=[img2])
        tif_path = tmp_path / "多页.tif"
        tif_path.write_bytes(buf.getvalue())

        primary = FakeEngine("第页文本", 0.98)
        result = ImageParser(primary_engine=primary).parse(tif_path, tmp_path)

        assert primary.calls == 2
        md = result.md_path.read_text(encoding="utf-8")
        assert "## 第 1 页" in md and "## 第 2 页" in md
        assert len(list((result.md_path.parent / "images").iterdir())) == 2


class TestErrorHandling:
    def test_corrupt_image_raises_document_parse_error(self, patch_config, tmp_path):
        patch_config(ocr_secondary_engine="off")
        bad_path = tmp_path / "坏图.png"
        bad_path.write_bytes(b"garbage-not-image")
        with pytest.raises(DocumentParseError):
            ImageParser(primary_engine=FakeEngine("x", 0.9)).parse(bad_path, tmp_path)
