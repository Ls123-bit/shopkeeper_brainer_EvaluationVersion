"""
RapidOCR 主引擎（onnxruntime 推理，pip 直装无编译坑）

- 懒加载: RapidOCR 实例（含模型）在第一次 recognize() 时才创建
- 输入支持字节流: cv2 解码成 BGR 数组后交给引擎
"""

from typing import List

from knowledge.processor.import_processor.parsers.ocr.engine import OCRResult, OCREngine
from knowledge.processor.import_processor.parsers.ocr.preprocess import decode_image


class RapidOCREngine(OCREngine):
    name = "rapidocr"

    def __init__(self):
        super().__init__()
        self._engine = None  # 懒加载的 RapidOCR 实例

    def _get_engine(self):
        """
        懒加载引擎（首次调用时导入 + 初始化模型，耗时操作只做一次）
        """
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # 局部导入：未装包不影响其它节点
            self._engine = RapidOCR()
            self.logger.info("RapidOCR 引擎初始化完成")
        return self._engine

    def recognize(self, image_bytes: bytes) -> OCRResult:
        # 1. 字节流 -> BGR 数组
        img = decode_image(image_bytes)

        # 2. 推理（返回 [box, text, score] 列表，无文字时为 None）
        raw_result, _elapse = self._get_engine()(img)
        if not raw_result:
            return OCRResult(text="", avg_confidence=0.0)

        # 3. 汇总各行的文本与置信度
        texts: List[str] = []
        confidences: List[float] = []
        line_boxes: List = []
        for item in raw_result:
            box, text, score = item[0], item[1], float(item[2])
            texts.append(text)
            confidences.append(score)
            line_boxes.append(box)

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(text="\n".join(texts),
                         avg_confidence=avg_conf,
                         line_boxes=line_boxes)
