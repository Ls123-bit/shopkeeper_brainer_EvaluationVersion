"""
OCR 机制子包

对外暴露:
- OCREngine / OCRResult / score_ocr_result: 引擎抽象与打分（engine.py）
- RapidOCREngine: 主引擎（rapid_engine.py）
- TesseractEngine: 二级引擎（tesseract_engine.py）
- preprocess: 图像预处理流水线（preprocess.py）
- FormulaRecognizer / MathpixRecognizer: 公式识别（formula.py）
- RuleCorrector / LLMCorrector: 后处理校验（postprocess.py）
"""

from knowledge.processor.import_processor.parsers.ocr.engine import (
    OCREngine,
    OCRResult,
    printable_ratio,
    score_ocr_result,
)
from knowledge.processor.import_processor.parsers.ocr.formula import (
    FormulaRecognizer,
    MathpixRecognizer,
)
from knowledge.processor.import_processor.parsers.ocr.postprocess import (
    LLMCorrector,
    RuleCorrector,
)
from knowledge.processor.import_processor.parsers.ocr.rapid_engine import RapidOCREngine
from knowledge.processor.import_processor.parsers.ocr.tesseract_engine import TesseractEngine

__all__ = [
    "OCREngine", "OCRResult", "printable_ratio", "score_ocr_result",
    "RapidOCREngine", "TesseractEngine",
    "FormulaRecognizer", "MathpixRecognizer",
    "RuleCorrector", "LLMCorrector",
]
