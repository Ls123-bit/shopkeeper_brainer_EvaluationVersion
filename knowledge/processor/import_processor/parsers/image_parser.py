"""
扫描件图片解析器（jpg/png/gif/bmp/webp/tif/tiff）

OCR 链路编排（设计定稿 Q1-3~7）:
1. 拆帧: tif/tiff 多帧逐页拆（Pillow），其余格式单帧（原图）
2. 预处理: OCR_PREPROCESS 档位（默认 light = 灰度+去噪）
3. 主引擎 RapidOCR 识别 -> 打分 score = 0.7×置信度 + 0.3×可打印占比
4. 低置信度 -> 二级引擎 Tesseract 对比（full 预处理后重试），取高分
5. 公式: 数学符号密度触发 + MATHPIX_API_KEY 配置才跑，成功后替换整段文本并跳过规则纠错
6. 规则纠错必跑；LLM 纠错 OCR_LLM_CORRECT=true 才跑
7. md 输出: # 标题 + 原图嵌入（复用下游 md_to_img_node 的 VL 总结）+ OCR 文本
"""

import io
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

from knowledge.processor.import_processor.config import get_config
from knowledge.processor.import_processor.exceptions import DocumentParseError
from knowledge.processor.import_processor.parsers.base import DocumentParser, ParseResult
from knowledge.processor.import_processor.parsers.ocr.engine import OCRResult, OCREngine, score_ocr_result
from knowledge.processor.import_processor.parsers.ocr.postprocess import LLMCorrector, RuleCorrector
from knowledge.processor.import_processor.parsers.ocr.preprocess import preprocess
from knowledge.processor.import_processor.parsers.ocr.rapid_engine import RapidOCREngine
from knowledge.processor.import_processor.parsers.ocr.tesseract_engine import TesseractEngine

# 多帧格式（每帧一页）
_MULTI_FRAME_EXTENSIONS = {".tif", ".tiff"}


class ImageParser(DocumentParser):
    name = "image_parser"
    supported_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}

    def __init__(self, primary_engine: Optional[OCREngine] = None,
                 secondary_engine: Optional[OCREngine] = None,
                 formula_recognizer=None):
        super().__init__()
        # 引擎可注入（单测用 mock），默认内部懒创建真实引擎
        self._primary_engine = primary_engine
        self._secondary_engine = secondary_engine
        self._secondary_checked = False  # 二级引擎是否已探测过（避免每帧重复探测）
        self._formula_recognizer = formula_recognizer

    # ==================== 主流程 ====================

    def parse(self, file_path: Path, output_dir: Path) -> ParseResult:
        # 1. 准备产物目录
        out_dir, images_dir = self._prepare_output_dir(file_path, output_dir)
        used_names = set()
        config = get_config()
        result = ParseResult(md_path=out_dir / f"{file_path.stem}.md", parser_name=self.name)
        warnings: List[str] = []

        # 2. 拆帧（多帧 tif 每帧一页）
        try:
            frames = self._decode_frames(file_path)
        except DocumentParseError:
            raise
        except Exception as e:
            raise DocumentParseError(message=f"图片解码失败: {e}",
                                     node_name=self.name, cause=e) from e

        # 3. 逐帧跑 OCR 链路（预处理/解码抛的 ValueError 统一包装成 DocumentParseError）
        page_texts: List[str] = []
        for frame_bytes in frames:
            try:
                text, frame_warnings = self._ocr_pipeline(frame_bytes, config)
            except ValueError as e:
                raise DocumentParseError(message=f"图像预处理失败: {e}",
                                         node_name=self.name, cause=e) from e
            warnings.extend(frame_warnings)
            page_texts.append(text)

        # 4. 组装 md（原图嵌入，让下游 md_to_img_node 做 VL 总结）
        md_parts = self._build_md(file_path, frames, page_texts, images_dir, used_names, warnings)
        md_content = "\n\n".join(md_parts)
        md_path = self._write_md(out_dir, file_path, md_content)
        result.md_path = md_path
        result.warnings = warnings

        self.logger.info(f"图片解析完成: {len(frames)} 帧")
        return result

    # ==================== 拆帧 ====================

    def _decode_frames(self, file_path: Path) -> List[bytes]:
        """
        拆出待识别的帧字节流列表

        - tif/tiff: 每帧转成独立 PNG（Pillow 逐帧 seek）
        - 其它格式: 原图字节整体作为单帧（嵌入 md 时也用它，保留原始质量）
        """
        raw = file_path.read_bytes()
        if file_path.suffix.lower() not in _MULTI_FRAME_EXTENSIONS:
            return [raw]

        img = Image.open(io.BytesIO(raw))
        frame_count = getattr(img, "n_frames", 1)
        frames: List[bytes] = []
        for frame_idx in range(frame_count):
            img.seek(frame_idx)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            frames.append(buf.getvalue())
        if frame_count > 1:
            self.logger.info(f"多帧 TIFF 拆出 {frame_count} 页")
        return frames

    # ==================== OCR 链路 ====================

    def _ocr_pipeline(self, frame_bytes: bytes, config) -> Tuple[str, List[str]]:
        """
        单帧的完整 OCR 链路，返回 (最终文本, 警告列表)
        """
        warnings: List[str] = []

        # 1. 预处理（首跑用配置档位）+ 主引擎识别
        feed = preprocess(frame_bytes, config.ocr_preprocess)
        primary_result = self._get_primary_engine().recognize(feed)
        score = score_ocr_result(primary_result)

        # 2. 低置信度 -> 二级引擎对比（full 预处理后重试，取高分）
        if score < config.ocr_confidence_threshold:
            secondary = self._get_secondary_engine(config)
            if secondary is not None:
                warnings.append(f"主引擎得分 {score:.2f} 低于阈值，已用 Tesseract 对比择优")
                retry_feed = preprocess(frame_bytes, "full")
                secondary_result = secondary.recognize(retry_feed)
                if score_ocr_result(secondary_result) > score:
                    self.logger.info("二级引擎得分更高，采用 Tesseract 结果")
                    primary_result = secondary_result
            else:
                warnings.append(f"主引擎得分 {score:.2f} 低于阈值（无二级引擎可用，维持原结果）")

        text = primary_result.text
        if not text.strip():
            warnings.append("本帧未识别到文字")
            return "", warnings

        # 3. 公式识别（触发 + 配置了 key 才跑；成功后替换文本并跳过纠错层）
        formula_recognizer = self._get_formula_recognizer(config)
        if formula_recognizer is not None and formula_recognizer.detect(text):
            math_md = formula_recognizer.recognize(frame_bytes)  # v1 整图级
            if math_md:
                text = math_md
                return text, warnings
            warnings.append("公式识别失败或未配置，公式区域按普通 OCR 文本输出")

        # 4. 规则纠错（必跑）
        text = RuleCorrector().correct(text)

        # 5. LLM 纠错（可选增强，失败自动保留原文）
        if config.ocr_llm_correct:
            text = LLMCorrector().correct(text)

        return text, warnings

    # ==================== 引擎懒加载 ====================

    def _get_primary_engine(self) -> OCREngine:
        """主引擎（注入优先，否则 RapidOCR 懒创建）"""
        if self._primary_engine is None:
            self._primary_engine = RapidOCREngine()
        return self._primary_engine

    def _get_secondary_engine(self, config) -> Optional[OCREngine]:
        """
        二级引擎（只在需要时探测一次）

        - OCR_SECONDARY_ENGINE=off -> 永不启用
        - auto -> shutil.which 探测到 tesseract 才启用
        """
        if self._secondary_checked:
            return self._secondary_engine
        self._secondary_checked = True
        if self._secondary_engine is None and config.ocr_secondary_engine == "auto":
            candidate = TesseractEngine()
            if candidate.is_available():
                self._secondary_engine = candidate
            else:
                self.logger.info("未检测到 Tesseract，跳过二级引擎对比")
        return self._secondary_engine

    def _get_formula_recognizer(self, config):
        """公式识别器（MATHPIX_API_KEY 配置才创建，格式 app_id:app_key）"""
        if self._formula_recognizer is None:
            from knowledge.processor.import_processor.parsers.ocr.formula import (
                create_mathpix_recognizer,
            )
            self._formula_recognizer = create_mathpix_recognizer(config.mathpix_api_key)
        return self._formula_recognizer

    # ==================== md 组装 ====================

    def _build_md(self, file_path: Path, frames: List[bytes], page_texts: List[str],
                  images_dir: Path, used_names: set, warnings: List[str]) -> List[str]:
        """
        md 结构:
        - 单帧: # 标题 -> 原图引用 -> ## OCR 识别结果 -> 文本
        - 多帧: # 标题 -> 每帧一个 ## 第 N 页 小节（页图引用 + 文本）
        """
        parts: List[str] = [f"# {file_path.stem}"]

        if len(frames) == 1:
            # 1. 单帧：嵌入原图（保留原始格式与质量）
            ref = self._copy_image(images_dir, file_path, used_names)
            parts.append(f"![]({ref})")
            text = page_texts[0]
            if text.strip():
                parts.append("## OCR 识别结果")
                parts.append(text)
            return parts

        # 2. 多帧：每页一个小节
        for idx, (frame_bytes, text) in enumerate(zip(frames, page_texts), start=1):
            parts.append(f"## 第 {idx} 页")
            ref = self._save_image(images_dir, frame_bytes, ".png", used_names)
            parts.append(f"![]({ref})")
            if text.strip():
                parts.append(text)
        return parts
