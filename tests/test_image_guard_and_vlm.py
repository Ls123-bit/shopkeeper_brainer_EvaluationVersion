"""图片 URL 白名单后置校验与 md_to_img_node VLM 加固单元测试（纯离线，不连外部服务）。"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from knowledge.prompts.query_prompt import ANSWER_PROMPT
from knowledge.processor.query_processor.nodes.answer_output_node import (
    AnswerOutPutNode,
    sanitize_answer_images,
)
from knowledge.processor.import_processor.nodes.md_to_img_node import (
    ImageContext,
    ImageInfo,
    _DEFAULT_IMAGE_FALLBACK,
    _VLMSummarizer,
    _clean_vlm_summary,
    _infer_image_mime,
)


VALID_URL_WITH_SPACES_AND_PARENS = (
    "http://MINIO_HOST:9000/knowledge-base-v1/"
    "HUAWEI MateStation S 12代酷睿版 用户指南-(PUC,Windows11_02,zh-cn)/"
    "621be1d7752348735664e224925f70d7452e3f65643b55ea2507031c3dac50e4.jpg"
)
VALID_URL_2 = "http://MINIO_HOST:9000/knowledge-base-v1/hak180/panel.png"
FAKE_URL = "https://example.com/fake-diagram.jpg"


def _make_docs(*urls: str) -> list[dict]:
    return [
        {"content": f"参考段落：![接口图]({u})\n详情见说明。"}
        for u in urls
    ]


# ────────────────────── 1. ANSWER_PROMPT 强约束检查 ──────────────────────


def test_answer_prompt_removes_placeholder_and_adds_strict_rule():
    assert "<图片URL1>" not in ANSWER_PROMPT
    assert "<图片URL2>" not in ANSWER_PROMPT
    assert "严禁编造" in ANSWER_PROMPT
    assert "【图片】" in ANSWER_PROMPT


# ────────────────────── 2. sanitize_answer_images ──────────────────────


def test_sanitize_removes_all_fake_urls_and_image_header():
    docs = _make_docs(VALID_URL_2)
    raw = f"机身背面有多个接口。\n\n【图片】\n{FAKE_URL}\nhttps://example.com/other.png"
    cleaned = sanitize_answer_images(raw, docs)
    assert cleaned == "机身背面有多个接口。"
    assert "【图片】" not in cleaned
    assert "example.com" not in cleaned


def test_sanitize_keeps_valid_minio_url_with_spaces_and_parens():
    docs = _make_docs(VALID_URL_WITH_SPACES_AND_PARENS)
    raw = (
        f"电源键在前面板左上角。\n\n【图片】\n"
        f"<{VALID_URL_WITH_SPACES_AND_PARENS}>\n"
        f"{FAKE_URL}"
    )
    cleaned = sanitize_answer_images(raw, docs)
    assert cleaned == f"电源键在前面板左上角。\n\n【图片】\n{VALID_URL_WITH_SPACES_AND_PARENS}"


def test_sanitize_supports_url_encoded_spaces_in_whitelist():
    docs = _make_docs(VALID_URL_WITH_SPACES_AND_PARENS)
    encoded = VALID_URL_WITH_SPACES_AND_PARENS.replace(" ", "%20")
    raw = f"见下图：\n\n【图片】\n{encoded}"
    cleaned = sanitize_answer_images(raw, docs)
    assert "【图片】" in cleaned
    assert encoded in cleaned


def test_sanitize_removes_fake_inline_markdown_and_bare_image_urls():
    docs = _make_docs(VALID_URL_WITH_SPACES_AND_PARENS)
    raw = (
        f"外观见 ![合法图]({VALID_URL_WITH_SPACES_AND_PARENS})，"
        f"不要看 ![伪造图]({FAKE_URL}) 或 https://evil.test/pic.png 。"
    )
    cleaned = sanitize_answer_images(raw, docs)
    assert VALID_URL_WITH_SPACES_AND_PARENS in cleaned
    assert FAKE_URL not in cleaned
    assert "evil.test" not in cleaned


def test_sanitize_drops_empty_image_block_when_no_docs():
    raw = "该型号不支持蓝牙。\n\n【图片】\n"
    assert sanitize_answer_images(raw, []) == "该型号不支持蓝牙。"


# ────────────────────── 3. 流式 _stream_llm 缓冲防闪现 ──────────────────────


def test_stream_llm_buffers_split_marker_and_drops_fake_image_block():
    node = AnswerOutPutNode.__new__(AnswerOutPutNode)
    chunks = [
        SimpleNamespace(content="接口位于机身背面。"),
        SimpleNamespace(content="\n\n【图"),
        SimpleNamespace(content="片】\n"),
        SimpleNamespace(content=f"{FAKE_URL}\n"),
    ]
    fake_llm = MagicMock()
    fake_llm.stream.return_value = iter(chunks)

    pushed: list[str] = []
    with patch(
        "knowledge.processor.query_processor.nodes.answer_output_node.push_sse_event",
        side_effect=lambda task_id, event, data: pushed.append(data.get("delta", "")),
    ):
        ans = node._stream_llm("t1", "prompt", fake_llm, reranked_docs=[])

    streamed_text = "".join(pushed)
    assert "【图片】" not in streamed_text
    assert FAKE_URL not in streamed_text
    assert "接口位于机身背面。" in streamed_text
    assert ans == "接口位于机身背面。"


def test_stream_llm_pushes_only_valid_images_after_buffering():
    node = AnswerOutPutNode.__new__(AnswerOutPutNode)
    docs = _make_docs(VALID_URL_2)
    chunks = [
        SimpleNamespace(content="操作面板如下："),
        SimpleNamespace(content="\n\n【图片】\n"),
        SimpleNamespace(content=f"{FAKE_URL}\n{VALID_URL_2}"),
    ]
    fake_llm = MagicMock()
    fake_llm.stream.return_value = iter(chunks)

    pushed: list[str] = []
    with patch(
        "knowledge.processor.query_processor.nodes.answer_output_node.push_sse_event",
        side_effect=lambda task_id, event, data: pushed.append(data.get("delta", "")),
    ):
        ans = node._stream_llm("t2", "prompt", fake_llm, reranked_docs=docs)

    streamed_text = "".join(pushed)
    assert FAKE_URL not in streamed_text
    assert VALID_URL_2 in streamed_text
    assert "【图片】" in streamed_text
    assert ans == f"操作面板如下：\n\n【图片】\n{VALID_URL_2}"


# ────────────────────── 4. md_to_img_node VLM 加固 ──────────────────────


def test_vlm_helpers_mime_and_clean_summary():
    assert _infer_image_mime("a/b/c.PNG") == "image/png"
    assert _infer_image_mime("a/b/c.webp") == "image/webp"
    assert _infer_image_mime("a/b/c.unknown") == "image/jpeg"
    assert _clean_vlm_summary("<think>推理过程\n多行</think>\n前面板\n接口布局  示意图") == "前面板 接口布局 示意图"


def test_vlm_summarizer_passes_enable_thinking_false_and_dynamic_mime(tmp_path):
    img_file = tmp_path / "demo.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    info = ImageInfo(
        name="demo.png",
        path=str(img_file),
        imag_context=ImageContext(head="外观", pre_text="上文", post_text="下文"),
    )

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="<think>ok</think>\n主机前面板\n接口图"))]
    )

    summarizer = _VLMSummarizer(logging.getLogger("test_vlm"), requests_per_minute=60)
    res = summarizer._summary_one("手册", info, fake_client, "qwen3-vl-plus")

    assert res == "主机前面板 接口图"
    kwargs = fake_client.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"enable_thinking": False}
    img_url = kwargs["messages"][0]["content"][1]["image_url"]["url"]
    assert img_url.startswith("data:image/png;base64,")


def test_vlm_summarizer_unified_fallback_on_client_error_and_empty_response(tmp_path):
    img_file = tmp_path / "demo.jpg"
    img_file.write_bytes(b"\xff\xd8\xff")
    info = ImageInfo(
        name="demo.jpg",
        path=str(img_file),
        imag_context=ImageContext(head="", pre_text="", post_text=""),
    )
    summarizer = _VLMSummarizer(logging.getLogger("test_vlm"), requests_per_minute=60)

    # 1. 客户端初始化失败统一返回 "暂无图片描述"
    with patch(
        "knowledge.processor.import_processor.nodes.md_to_img_node.AIClients.get_vlm_client",
        side_effect=RuntimeError("no key"),
    ):
        res_all = summarizer._summary_all("手册", [info], "qwen3-vl-plus")
    assert res_all["demo.jpg"] == _DEFAULT_IMAGE_FALLBACK

    # 2. 模型返回空字符串时统一降级
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="<think>only think</think>   "))]
    )
    assert summarizer._summary_one("手册", info, fake_client, "qwen3-vl-plus") == _DEFAULT_IMAGE_FALLBACK
