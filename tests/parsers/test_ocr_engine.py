"""
OCR 打分与预处理测试
"""
import pytest

from knowledge.processor.import_processor.parsers.ocr.engine import (
    OCRResult,
    printable_ratio,
    score_ocr_result,
)
from knowledge.processor.import_processor.parsers.ocr.preprocess import (
    decode_image,
    preprocess,
)


class TestPrintableRatio:
    def test_normal_text(self):
        assert printable_ratio("电压测量 220V") == pytest.approx(1.0)

    def test_mojibake_lowers_ratio(self):
        ratio = printable_ratio("电压�测量")
        assert 0 < ratio < 1.0

    def test_empty_text(self):
        assert printable_ratio("") == 0.0

    def test_whitespace_only(self):
        assert printable_ratio("  \n\t ") == 0.0


class TestScoreFormula:
    def test_perfect_score_is_one(self):
        """定稿公式: 0.7×置信度 + 0.3×可打印占比 -> 全满分 = 1.0"""
        assert score_ocr_result(OCRResult("正常文本", 1.0)) == pytest.approx(1.0)

    def test_empty_result_is_zero(self):
        assert score_ocr_result(OCRResult("", 0.0)) == 0.0

    def test_weight_balance(self):
        """置信度 0.5、占比 1.0 -> 0.7×0.5 + 0.3×1.0 = 0.65"""
        assert score_ocr_result(OCRResult("文本", 0.5)) == pytest.approx(0.65)


class TestPreprocess:
    def test_none_returns_original(self, png_bytes):
        assert preprocess(png_bytes, "none") is png_bytes

    def test_unknown_level_returns_original(self, png_bytes):
        assert preprocess(png_bytes, "weird") is png_bytes

    def test_light_returns_decodable_png(self, png_bytes):
        out = preprocess(png_bytes, "light")
        assert out != png_bytes  # 确实处理过
        decode_image(out)  # 能解回来

    def test_full_returns_binary_png(self, png_bytes):
        out = preprocess(png_bytes, "full")
        decode_image(out)

    def test_invalid_bytes_raise(self):
        with pytest.raises(ValueError):
            preprocess(b"not-an-image", "light")
