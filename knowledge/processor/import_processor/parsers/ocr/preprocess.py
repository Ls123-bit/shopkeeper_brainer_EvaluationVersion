"""
图像预处理流水线（OpenCV）

三档位（OCR_PREPROCESS 配置）:
- none:  原图直接送 OCR
- light: 灰度化 + 高斯去噪（默认档）
- full:  在 light 基础上追加 OTSU 自适应二值化（低置信度重试时才升级到这档）

设计定稿：预处理参与「重试升级」——首跑用 light，低置信度重跑用 full
"""

from typing import Optional

import cv2
import numpy as np


def decode_image(image_bytes: bytes) -> np.ndarray:
    """
    字节流 -> OpenCV BGR 数组（解码失败抛 ValueError）
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("图像解码失败：不是有效的图片字节流")
    return img


def encode_png(img: np.ndarray) -> bytes:
    """
    OpenCV 数组 -> PNG 字节流
    """
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("图像编码 PNG 失败")
    return buf.tobytes()


def preprocess(image_bytes: bytes, level: Optional[str] = "light") -> bytes:
    """
    按档位预处理图片，返回处理后的 PNG 字节流

    Args:
        image_bytes: 原图字节流
        level:       none / light / full（未知档位按 none 处理）

    Returns:
        bytes: 预处理后的 PNG 字节流（none 档原样返回）
    """
    # 1. none / 未知档位：原图直出
    if level not in ("light", "full"):
        return image_bytes

    # 2. 解码 -> 灰度化
    img = decode_image(image_bytes)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. 高斯去噪（light 及以上都做）
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # 4. full 档追加 OTSU 二值化（自适应阈值，适合扫描件黑白化）
    if level == "full":
        _, denoised = cv2.threshold(denoised, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 5. 编码回 PNG
    return encode_png(denoised)
