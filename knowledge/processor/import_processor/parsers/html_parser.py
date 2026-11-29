"""
HTML (.html/.htm) 解析器

转换规则：
1. bs4 预清洗: 去掉 script/style/noscript/注释
2. 图片引用分治:
   - 本地相对路径且文件存在 -> 拷贝进 images/ 并改写引用（下游 VL 总结 + MinIO）
   - data: URI base64 图片   -> 解码落盘成文件（避免巨型 data URI 污染切片）
   - 远程 URL / 本地不存在的路径 -> 原样保留（md_to_img_node 找不到会自动跳过，不报错）
3. html2text 转 Markdown（body_width=0 关闭自动折行）
"""

import base64
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlparse

import html2text
from bs4 import BeautifulSoup

from knowledge.processor.import_processor.exceptions import DocumentParseError
from knowledge.processor.import_processor.parsers.base import DocumentParser, ParseResult

# 用于 data URI -> 扩展名的映射
_MIME_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif",
             "image/webp": ".webp", "image/bmp": ".bmp"}


class HtmlParser(DocumentParser):
    name = "html_parser"
    supported_extensions = {".html", ".htm"}

    def parse(self, file_path: Path, output_dir: Path) -> ParseResult:
        # 1. 准备产物目录
        out_dir, images_dir = self._prepare_output_dir(file_path, output_dir)
        used_names = set()

        # 2. 读文件 + bs4 解析（html 文件编码多变，让 bs4 自己嗅探）
        try:
            soup = BeautifulSoup(file_path.read_bytes(), "lxml")
        except Exception as e:
            raise DocumentParseError(message=f"html 解析失败: {e}",
                                     node_name=self.name, cause=e) from e

        # 3. 预清洗：去掉脚本样式和注释
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()

        # 4. 处理 <img> 引用（分治），返回警告
        result_warnings = self._rewrite_images(soup, file_path, images_dir, used_names)

        # 5. html2text 转 Markdown
        converter = html2text.HTML2Text()
        converter.body_width = 0  # 关闭自动折行，避免中文被切得七零八落
        md_content = converter.handle(str(soup)).strip()
        md_path = self._write_md(out_dir, file_path, md_content)

        self.logger.info(f"html 解析完成: {len(md_content)} 字符")
        return ParseResult(md_path=md_path, parser_name=self.name, warnings=result_warnings)

    # ==================== 图片引用分治 ====================

    def _rewrite_images(self, soup: BeautifulSoup, file_path: Path,
                        images_dir: Path, used_names: set) -> list:
        """
        遍历全部 <img>，按三类分治处理，返回警告列表
        """
        warnings = []
        for img in soup.find_all("img"):
            src = (img.get("src") or "").strip()
            if not src:
                img.decompose()  # 没有 src 的死节点直接删
                continue

            # 1. data URI -> 解码落盘
            if src.startswith("data:"):
                ref = self._save_data_uri(src, images_dir, used_names)
                if ref:
                    img["src"] = ref
                else:
                    img.decompose()
                    warnings.append("无法解码的 data URI 图片已删除")
                continue

            # 2. 远程 URL -> 原样保留
            if urlparse(src).scheme in ("http", "https"):
                continue

            # 3. 本地相对路径 -> 存在则拷贝改写，不存在保留并警告
            local_path = (file_path.parent / unquote(src)).resolve()
            if local_path.is_file():
                ref = self._copy_image(images_dir, local_path, used_names)
                img["src"] = ref
            else:
                warnings.append(f"html 引用的本地图片不存在，保留原引用: {src}")
                self.logger.warning(f"本地图片不存在: {local_path}")
        return warnings

    def _save_data_uri(self, src: str, images_dir: Path, used_names: set) -> str:
        """
        data:image/png;base64,xxx -> 存盘并返回 images/ 引用名
        """
        try:
            header, payload = src.split(",", 1)
            mime = header.split(":", 1)[1].split(";", 1)[0]
            image_bytes = base64.b64decode(payload)
        except Exception as e:
            self.logger.warning(f"data URI 解码失败: {e}")
            return ""

        ext = _MIME_EXT.get(mime) or mimetypes.guess_extension(mime) or ".png"
        return self._save_image(images_dir, image_bytes, ext, used_names)
