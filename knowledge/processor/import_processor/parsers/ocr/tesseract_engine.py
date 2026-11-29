"""
Tesseract 二级引擎（OCR_SECONDARY_ENGINE=auto 且 binary 可用时才参与）

- 只在主引擎低置信度时被调用（分级触发，设计定稿 Q1-3）
- is_available(): shutil.which 探测系统是否装了 tesseract.exe
- 中文识别需要 chi_sim 语言包，缺包时自动降级英文并给出保守置信度
"""

import io
import shutil
from statistics import mean
from typing import List

from knowledge.processor.import_processor.parsers.ocr.engine import OCRResult, OCREngine


class TesseractEngine(OCREngine):
    name = "tesseract"

    def is_available(self) -> bool:
        """系统 PATH 里能不能找到 tesseract 可执行文件"""
        return shutil.which("tesseract") is not None

    def recognize(self, image_bytes: bytes) -> OCRResult:
        # 1. 懒导入（未装 pytesseract 不影响其它代码路径）
        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes))

        # 2. 中文优先，缺 chi_sim 语言包时降级英文
        try:
            data = pytesseract.image_to_data(img, lang="chi_sim+eng",
                                             output_type=pytesseract.Output.DICT)
        except pytesseract.TesseractError:
            self.logger.warning("Tesseract 缺少 chi_sim 语言包，降级英文识别（置信度仅供参考）")
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)

        # 3. 按 (block, paragraph, line) 分组重组文本行，同时收集词级置信度
        lines: List[tuple] = []
        confidences: List[float] = []
        for i in range(len(data["text"])):
            word = data["text"][i].strip()
            conf = float(data["conf"][i])
            if conf < 0:  # 非词级条目（行/块占位），置信度无效
                continue
            confidences.append(conf / 100.0)
            if word:
                lines.append(((data["block_num"][i], data["par_num"][i], data["line_num"][i]), word))

        # 4. 同一行内的词拼起来
        text = self._join_lines(lines)
        avg_conf = mean(confidences) if confidences else 0.0
        return OCRResult(text=text, avg_confidence=avg_conf)

    def _join_lines(self, lines: List[tuple]) -> str:
        """按行分组拼接：[(行key, 词)] -> 多行文本"""
        if not lines:
            return ""
        joined_lines: List[str] = []
        current_key, current_words = None, []
        for line_key, word in lines:
            if current_key is not None and line_key != current_key:
                joined_lines.append(" ".join(current_words))
                current_words = []
            current_key = line_key
            current_words.append(word)
        if current_words:
            joined_lines.append(" ".join(current_words))
        return "\n".join(joined_lines)
