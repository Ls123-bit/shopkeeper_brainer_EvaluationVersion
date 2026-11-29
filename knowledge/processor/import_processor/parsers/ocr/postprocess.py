"""
OCR 后处理校验（设计定稿 Q1-7）

两级结构:
1. RuleCorrector 规则层: 必跑、零成本。正则修正高频 OCR 混淆
   （字母间的 0/O、字母间的 1/l、单词内的 rn/m），上下文限定在拉丁字母之间，
   不会碰中文和数字
2. LLMCorrector LLM 纠错层: 默认关（OCR_LLM_CORRECT=true 开启），只对全文做
   「纠错不改义」重写；调用失败时原样返回（增强层失败不影响主流程）
"""

import re

from knowledge.processor.import_processor.config import get_config

# 规则层修正表（保守集：只动明显混淆，且用字母上下文限定范围）
_RULES = [
    # (pattern, replacement, 说明)
    (re.compile(r"(?<=[A-Za-z])0(?=[A-Za-z])"), "O", "字母之间的 0 多为大写 O"),
    (re.compile(r"(?<=[A-Za-z])1(?=[A-Za-z])"), "l", "字母之间的 1 多为小写 l"),
    (re.compile(r"(?<=[A-Za-z])rn(?=[A-Za-z])"), "m", "字母之间的 rn 多为 m"),
]


class RuleCorrector:
    """
    规则层纠错（无条件跑）
    """

    def correct(self, text: str) -> str:
        for pattern, replacement, _desc in _RULES:
            text = pattern.sub(replacement, text)
        return text


class LLMCorrector:
    """
    LLM 纠错层（OCR_LLM_CORRECT=true 时才用）

    - 复用 AIClients.get_vlm_client()（OpenAI 兼容客户端）
    - 模型用 config.default_model（设计定稿 Q2-7）
    - 失败降级: 返回原文 + warning，不影响导入主流程
    """

    name = "llm_corrector"

    def __init__(self):
        self.logger = None  # 由 _ensure_logger 初始化（AIClients 导入较重，懒加载）
        self._client = None

    def _ensure_client(self):
        """懒加载 OpenAI 兼容客户端与日志器"""
        if self._client is None:
            from knowledge.utils.client.ai_clients import AIClients
            import logging
            self.logger = logging.getLogger(f"import.ocr.{self.name}")
            self._client = AIClients.get_vlm_client()
        return self._client

    def correct(self, text: str, model: str = "") -> str:
        # 1. 空文本直接返回
        if not text or not text.strip():
            return text

        # 2. 调 LLM 重写（纠错不改义）
        client = self._ensure_client()
        target_model = model or get_config().default_model
        prompt = (
            "你是 OCR 校对员。下面是一段 OCR 识别出的文本，其中可能存在识别错误、"
            "乱码或断词。请只修正明显的识别错误，严格保持原意、原有行数和内容顺序，"
            "不要增删信息、不要翻译、不要添加任何解释，直接返回修正后的全文。\n\n"
            f"{text}"
        )
        try:
            resp = client.chat.completions.create(
                model=target_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            corrected = resp.choices[0].message.content.strip()
            return corrected or text
        except Exception as e:
            self.logger.warning(f"LLM 纠错失败，保留原文: {e}")
            return text
