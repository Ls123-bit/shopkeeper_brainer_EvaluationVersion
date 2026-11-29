"""
FormulaRecognizer 判定逻辑与 Mathpix key 解析测试（不发真实网络请求）
"""
import pytest
from PIL import Image
import io

from knowledge.processor.import_processor.parsers.ocr.formula import (
    FormulaRecognizer,
    create_mathpix_recognizer,
)


class _NullRecognizer(FormulaRecognizer):
    """只测 detect 的空实现"""
    name = "null"

    def recognize(self, image_bytes):
        return None


class TestFormulaDetect:
    def test_plain_text_not_triggered(self):
        assert _NullRecognizer().detect("本仪表用于测量电压和电流，量程600V") is False

    def test_math_symbols_triggered(self):
        assert _NullRecognizer().detect("设 f(x)=∑xi，i=1..n，且 ∫f(x)dx>0") is True

    def test_absolute_count_triggers(self):
        """绝对数 >= 3 就触发，不依赖密度"""
        assert _NullRecognizer().detect("∑ ∫ √") is True

    def test_empty_text(self):
        assert _NullRecognizer().detect("") is False


class TestMathpixKeyParsing:
    def test_valid_key_pair(self):
        recognizer = create_mathpix_recognizer("my_app_id:my_app_key")
        assert recognizer is not None
        assert recognizer.app_id == "my_app_id"
        assert recognizer.app_key == "my_app_key"

    def test_empty_key_disables(self):
        assert create_mathpix_recognizer("") is None

    def test_key_without_colon_disables(self):
        assert create_mathpix_recognizer("just_one_token") is None

    def test_empty_part_disables(self):
        assert create_mathpix_recognizer(":app_key") is None
        assert create_mathpix_recognizer("app_id:") is None
