"""
文档解析器抽象基类

定义统一的多格式解析接口规范：
1. DocumentParser: 所有格式解析器的抽象基类
2. ParseResult: 解析结果的统一载体

设计要点：
- 解析器不碰 LangGraph 的 state（保持可独立单测）
- 节点层（parse_to_md_node）负责把 ParseResult 映射回 state
- 产物目录约定: {output_dir}/{stem}_parsed/{stem}.md + images/ 子目录
  （md_to_img_node 固定在 md_path.parent / "images" 找图片，见 md_to_img_node.py）
"""

import logging
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, List, Set, Tuple


@dataclass
class ParseResult:
    """
    一次解析的统一结果

    - md_path:        产出的 Markdown 文件路径（下游节点只认这个）
    - parser_name:    用了哪个解析器（如 "docx_parser"），写进 state 方便排查
    - warnings:       非致命警告（如"未配 MATHPIX_API_KEY，公式按普通文本输出"）
                      注意：warnings 只走 logger，不进 state（前端保持最小改动）
    """
    md_path: Path
    parser_name: str
    warnings: List[str] = field(default_factory=list)

    def add_warning(self, message: str):
        """追加一条警告（日志由解析器自己打，数据类不碰 logger）"""
        self.warnings.append(message)


class DocumentParser(ABC):
    """
    所有格式解析器的抽象基类

    子类只需要：
    1. 覆盖 name 和 supported_extensions（工厂注册的依据）
    2. 实现 parse() 把文件转成 Markdown，产物按目录约定落盘

    使用示例:
        class DocxParser(DocumentParser):
            name = "docx_parser"
            supported_extensions = {".docx"}

            def parse(self, file_path, output_dir) -> ParseResult:
                ...
    """

    name: str = "document_parser"  # 解析器名称，子类必须覆盖
    supported_extensions: ClassVar[Set[str]] = set()  # 支持的后缀集合（工厂注册依据）

    def __init__(self):
        self.logger = logging.getLogger(f"import.parser.{self.name}")

    @abstractmethod
    def parse(self, file_path: Path, output_dir: Path) -> ParseResult:
        """
        把 file_path 指向的文档解析成 Markdown 并落盘

        Args:
            file_path:  源文件路径
            output_dir: 输出根目录（解析器会在其下创建 {stem}_parsed/ 子目录）

        Returns:
            ParseResult: md 路径 + 解析器名 + 警告列表

        Raises:
            DocumentParseError: 解析失败（文件损坏、引擎异常等），fail-fast
        """
        pass

    # ==================== 产物落盘的公共约定 ====================

    def _prepare_output_dir(self, file_path: Path, output_dir: Path) -> Tuple[Path, Path]:
        """
        创建本文件的专属产物目录

        约定: {output_dir}/{stem}_parsed/ + images/ 子目录
        与 MinerU 的 {stem}/hybrid_auto/ 目录互不冲突

        Returns:
            (产物目录, 图片目录)
        """
        out_dir = output_dir / f"{file_path.stem}_parsed"
        images_dir = out_dir / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(exist_ok=True)
        return out_dir, images_dir

    def _write_md(self, out_dir: Path, file_path: Path, md_content: str) -> Path:
        """
        把 md 内容写入产物目录，返回 md 路径（md_path 指向它）
        """
        md_path = out_dir / f"{file_path.stem}.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        self.logger.info(f"Markdown 已写入: {md_path}")
        return md_path

    def _save_image(self, images_dir: Path, image_bytes: bytes, ext: str,
                    used_names: Set[str]) -> str:
        """
        保存一张图片到 images/ 目录，返回相对于 md 的引用名（images/xxx.png）

        同名图片自动去重（img_001.png / img_002.png ...）
        """
        ext = ext.lower().lstrip(".")
        if not ext:
            ext = "png"
        idx = 1
        while True:
            img_name = f"img_{idx:03d}.{ext}"
            if img_name not in used_names:
                break
            idx += 1
        used_names.add(img_name)

        img_path = images_dir / img_name
        with open(img_path, "wb") as f:
            f.write(image_bytes)
        return f"images/{img_name}"

    def _copy_image(self, images_dir: Path, source_path: Path,
                    used_names: Set[str]) -> str:
        """
        把一张已存在的图片文件拷进 images/ 目录，返回 md 引用名
        （html 本地图片、扫描件原图复用这个方法）
        """
        return self._save_image(images_dir, source_path.read_bytes(),
                                source_path.suffix, used_names)
