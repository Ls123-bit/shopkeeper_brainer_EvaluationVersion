"""
OCR 引擎抽象与识别结果定义

1. OCRResult: 一次识别的统一结果（文本 / 平均置信度 / 行框预留）
2. OCREngine: 引擎抽象基类（RapidOCR / Tesseract 各自实现）
3. score_ocr_result: 打分公式（设计定稿: 0.7×平均置信度 + 0.3×可打印字符占比）
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class OCRResult:
    """
    一次 OCR 识别的统一结果

    - text:           识别出的文本（按行拼接）
    - avg_confidence: 平均置信度 0~1（无置信度概念的引擎给保守估计值）
    - line_boxes:     行级坐标框（区域级公式识别 v2 预留，v1 不用）
    """
    text: str
    avg_confidence: float
    line_boxes: List = field(default_factory=list)


def printable_ratio(text: str) -> float:
    """
    可打印字符占比（空白字符不计入分母）：衡量乱码程度

    - 全是正常文字 -> 接近 1.0
    - 混入乱码/替换符 -> 明显下降（U+FFFD 替换符 isprintable() 为 True，要显式排除）
    - 空文本 -> 0.0
    """
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    printable = sum(1 for c in chars if c.isprintable() and c != "\ufffd")
    return printable / len(chars)


def score_ocr_result(result: OCRResult) -> float:
    """
    OCR 结果打分（设计定稿公式）:

        score = 平均置信度 × 0.7 + 可打印字符占比 × 0.3

    score 低于 OCR_CONFIDENCE_THRESHOLD（默认 0.6）时触发二级引擎对比
    """
    return 0.7 * result.avg_confidence + 0.3 * printable_ratio(result.text)


class OCREngine(ABC):
    """
    OCR 引擎抽象基类

    实现要求：
    - recognize() 接收图片字节流（PNG/JPG 均可），返回 OCRResult
    - 引擎内部的重资源初始化（模型加载）必须懒加载，构造函数保持轻量
    """

    name: str = "ocr_engine"

    def __init__(self):
        self.logger = logging.getLogger(f"import.ocr.{self.name}")

    @abstractmethod
    def recognize(self, image_bytes: bytes) -> OCRResult:
        """
        对一张图片做文字识别

        Args:
            image_bytes: 图片字节流

        Returns:
            OCRResult: 识别结果（识别失败/无文字时返回空文本、0 置信度）
        """
        pass
