"""
公式识别（Mathpix API）

设计定稿（Q1-6 / Q2-6）:
1. 接口 FormulaRecognizer: detect() 判定疑似公式 + recognize() 返回含 LaTeX 的 md 片段
2. v1 整图级: OCR 文本中数学符号密度超阈值 -> 整张图送 Mathpix v3/text，用返回的混排 md
   替换纯 OCR 文本；v2 区域级（用 OCRResult.line_boxes 裁剪）预留接口
3. 只有配置了 MATHPIX_API_KEY 才启用；无 key / 调用失败 -> 普通 OCR 降级 + warning
4. MATHPIX_API_KEY 格式约定: "app_id:app_key"（Mathpix 官方是一对凭证，冒号拼接存一个变量）
"""

import base64
import re
from abc import ABC, abstractmethod
from typing import Optional

import requests

# 数学符号集合（出现密度超阈值即判定疑似含公式）
_MATH_SYMBOLS = "∑∫∮∏√±×÷≈≠≡≤≥∞π∂∇µΩΔΣΠΦαβγδεθλμπσφψω°⊥∥∠"
_MATH_PATTERN = re.compile("[" + re.escape(_MATH_SYMBOLS) + "]")

# 符号密度阈值：非空白字符里数学符号占比超过 2%，或绝对数 >= 3
_DENSITY_THRESHOLD = 0.02
_ABSOLUTE_THRESHOLD = 3

_MATHPIX_TEXT_URL = "https://api.mathpix.com/v3/text"


class FormulaRecognizer(ABC):
    """
    公式识别器抽象基类

    v2 区域级升级路径: recognize 拆成 recognize_region(image_bytes, box)，
    由调用方按 line_boxes 逐区域送识别后重组版面。
    """

    name: str = "formula_recognizer"

    def detect(self, ocr_text: str) -> bool:
        """
        疑似含公式判定（纯规则，不需要网络）
        """
        chars = [c for c in ocr_text if not c.isspace()]
        if not chars:
            return False
        hits = sum(1 for c in chars if _MATH_PATTERN.match(c))
        return hits >= _ABSOLUTE_THRESHOLD or hits / len(chars) > _DENSITY_THRESHOLD

    @abstractmethod
    def recognize(self, image_bytes: bytes) -> Optional[str]:
        """
        公式识别（整图级 v1）

        Returns:
            含 LaTeX 的 Markdown 文本；失败返回 None（调用方降级用普通 OCR 文本）
        """
        pass


class MathpixRecognizer(FormulaRecognizer):
    """
    Mathpix 实现（整图级）

    注意: Mathpix 返回的已经是高质量混排 md，调用方拿到成功结果后应跳过规则纠错层，
    避免纠错规则误伤 LaTeX 语法。
    """

    name = "mathpix"

    def __init__(self, app_id: str, app_key: str, timeout_seconds: int = 30):
        self.app_id = app_id
        self.app_key = app_key
        self.timeout_seconds = timeout_seconds

    def recognize(self, image_bytes: bytes) -> Optional[str]:
        # 1. 图片转 data URI（Mathpix 只收 URL 或 base64）
        data_uri = "data:image/png;base64," + base64.b64encode(image_bytes).decode()

        # 2. 调 v3/text（formats 只要 text，返回内容本身已含 $..$ / $$...$$ 的 LaTeX）
        try:
            resp = requests.post(
                _MATHPIX_TEXT_URL,
                json={
                    "src": data_uri,
                    "formats": ["text"],
                    "data_options": {"include_latex": True},
                },
                headers={"app_id": self.app_id, "app_key": self.app_key},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            body = resp.json()
        except Exception as e:
            self.logger.warning(f"Mathpix 调用失败，降级普通 OCR: {e}")
            return None

        # 3. 取识别文本（error_info 存在说明 API 层失败）
        if body.get("error_info") and body["error_info"].get("err_code"):
            self.logger.warning(f"Mathpix 返回错误: {body['error_info']}")
            return None
        text = body.get("text", "").strip()
        return text or None


def create_mathpix_recognizer(api_key_pair: str) -> Optional[MathpixRecognizer]:
    """
    按 "app_id:app_key" 约定解析 MATHPIX_API_KEY 并构造识别器

    Returns:
        MathpixRecognizer 或 None（格式不合法时）
    """
    if not api_key_pair or ":" not in api_key_pair:
        return None
    app_id, app_key = api_key_pair.split(":", 1)
    app_id, app_key = app_id.strip(), app_key.strip()
    if not app_id or not app_key:
        return None
    return MathpixRecognizer(app_id, app_key)
