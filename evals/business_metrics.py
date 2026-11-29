"""业务专项纯程序评测指标（零 LLM 成本）：
1. 图片链接幻觉检测（纯离线溯源校验，支持对历史报告复算）；
2. 商品消歧门控评测（pass / clarify / reject 准确率、误拦截率、误放行率、商品名命中率）。

独立审计历史报告用法：
    python -m evals.business_metrics --report evals/reports/run_20261129_085003.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

# 匹配【图片】独立区块（从【图片】到文末或下一个二级标题）
_IMAGE_BLOCK_RE = re.compile(r"【图片】(?P<body>[\s\S]*?)(?:\n##\s|\Z)")
# 匹配任意 http(s) URL（兼容尖括号 <url>、Markdown (url)、以及含中文/空格的 MinIO 路径）
_URL_LINE_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
# 尖括号包裹的 URL（如 <http://MINIO_HOST:9000/.../H3C LA2608.../xxx.jpg>，路径可能含空格）
_ANGLE_URL_RE = re.compile(r"<(https?://[^<>\r\n]+)>")
# Markdown 图片 ![alt](url)（路径可能含空格）
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((https?://[^\)\r\n]+)\)")
# 常见图片扩展名（用于识别正文中裸露的图片 URL）
_IMAGE_EXT_RE = re.compile(r"\.(?:jpg|jpeg|png|webp|gif|bmp|svg)(?:\?[^\s]*)?$", re.IGNORECASE)

# 消歧节点拦截话术特征（对齐 ItemNameConfirmedNode._decide）
_CLARIFY_PATTERNS = (
    r"不确定您指的是哪款产品",
    r"您是在询问以下产品吗",
)
_REJECT_PATTERNS = (
    r"无法识别您询问的具体产品名称",
    r"请提供更准确的产品名称或型号",
)
_CLARIFY_RE = re.compile("|".join(_CLARIFY_PATTERNS))
_REJECT_RE = re.compile("|".join(_REJECT_PATTERNS))


def _clean_url(url: str) -> str:
    return url.strip().rstrip(".,;。，；>）)]")


def _normalize_url(url: str) -> str:
    """对 URL 做轻量归一化（URL 解码 + 去首尾空白），消除 %20 与空格差异。"""
    return unquote(_clean_url(url))


def extract_image_urls(answer: str) -> tuple[list[str], bool]:
    """从回答文本中提取图片 URL 列表，并检测是否存在空的【图片】区块。

    提取来源（去重保序）：
    1. 【图片】区块内的尖括号 URL 或裸 URL（优先完整匹配含空格的尖括号 URL）；
    2. 正文中的 Markdown 图片 `![...](http...)`；
    3. 正文中带有常见图片后缀（.jpg/.png 等）的裸 URL。

    Returns:
        (urls, has_empty_image_block)
    """
    text = answer or ""
    urls: list[str] = []
    seen: set[str] = set()

    def _add(raw_url: str) -> None:
        cleaned = _clean_url(raw_url)
        if not cleaned:
            return
        norm = _normalize_url(cleaned)
        if norm not in seen:
            seen.add(norm)
            urls.append(cleaned)

    has_empty_image_block = False
    for block_match in _IMAGE_BLOCK_RE.finditer(text):
        body = block_match.group("body")
        block_urls: list[str] = []
        # 先抽尖括号完整 URL（支持路径中含空格，如 MinIO 文件名）
        for m in _ANGLE_URL_RE.finditer(body):
            block_urls.append(m.group(1))
        # 去掉已匹配的尖括号部分后再抽裸 URL（如 hw-011 没加尖括号的场景）
        stripped_body = _ANGLE_URL_RE.sub("", body)
        for line in stripped_body.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            if line_s.startswith(("http://", "https://")):
                block_urls.append(line_s)
            else:
                for m in _URL_LINE_RE.finditer(line_s):
                    block_urls.append(m.group(0))
        if not block_urls:
            has_empty_image_block = True
        for u in block_urls:
            _add(u)

    # 正文中的 Markdown 图片
    for m in _MD_IMAGE_RE.finditer(text):
        _add(m.group(1))

    # 正文中的裸图片后缀 URL
    for m in _URL_LINE_RE.finditer(text):
        candidate = m.group(0)
        if _IMAGE_EXT_RE.search(candidate):
            _add(candidate)

    return urls, has_empty_image_block


def compute_image_metrics(answer: str, contexts: list[str]) -> dict[str, Any]:
    """纯离线图片链接溯源校验：检查回答中每条图片 URL 是否真实出自 contexts 原文。"""
    urls, has_empty_block = extract_image_urls(answer)
    context_pool_raw = "\n".join(contexts or [])
    context_pool_unquoted = unquote(context_pool_raw)

    grounded = 0
    hallucinated: list[str] = []
    for url in urls:
        cleaned = _clean_url(url)
        norm = _normalize_url(cleaned)
        if cleaned in context_pool_raw or norm in context_pool_unquoted:
            grounded += 1
        else:
            hallucinated.append(cleaned)

    n_images = len(urls)
    return {
        "n_images": n_images,
        "n_grounded_images": grounded,
        "hallucinated_urls": hallucinated,
        "image_grounding_rate": (grounded / n_images) if n_images > 0 else None,
        "has_image_hallucination": 1.0 if hallucinated else 0.0,
        "empty_image_block": 1.0 if has_empty_block else 0.0,
    }


def classify_gate_action(item_names: list[str] | None, answer: str | None) -> str:
    """根据管道/消歧节点输出，判定实际门控动作：pass | clarify | reject。"""
    ans = (answer or "").strip()
    items = [x for x in (item_names or []) if isinstance(x, str) and x.strip()]

    if _CLARIFY_RE.search(ans):
        return "clarify"
    if _REJECT_RE.search(ans):
        return "reject"
    if items:
        return "pass"
    return "reject"


def _norm_item(name: str) -> str:
    return re.sub(r"\s+", "", (name or "").strip().lower())


def compute_gate_metrics(
    actual_gate: str,
    actual_items: list[str],
    expected_gate: str | None,
    expected_items: list[str] | None = None,
) -> dict[str, Any] | None:
    """计算单条用例的商品消歧门控指标；未标注 expected_gate 时返回 None。"""
    if not expected_gate:
        return None

    gate_correct = 1.0 if actual_gate == expected_gate else 0.0
    # 误拦截率仅在期望放行（pass）的样本上定义
    false_block = (
        (1.0 if actual_gate != "pass" else 0.0) if expected_gate == "pass" else None
    )
    # 误放行率仅在期望拦截（clarify / reject）的样本上定义
    false_pass = (
        (1.0 if actual_gate == "pass" else 0.0) if expected_gate != "pass" else None
    )

    exp_items = [x for x in (expected_items or []) if x.strip()]
    item_match: float | None = None
    if exp_items:
        actual_norm = [_norm_item(x) for x in (actual_items or []) if x.strip()]
        hits = sum(
            1
            for exp in exp_items
            if any(_norm_item(exp) in act or act in _norm_item(exp) for act in actual_norm)
        )
        item_match = hits / len(exp_items)

    return {
        "expected_gate": expected_gate,
        "actual_gate": actual_gate,
        "gate_correct": gate_correct,
        "false_block": false_block,
        "false_pass": false_pass,
        "item_match": item_match,
        "actual_items": list(actual_items or []),
    }


def audit_report_images(report_path: str) -> dict[str, Any]:
    """对历史评测报告 JSON 做零成本离线图片链接幻觉审计。"""
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    cases = report.get("cases", [])

    grounding_vals: list[float] = []
    hallucination_vals: list[float] = []
    empty_block_vals: list[float] = []
    findings: list[dict[str, Any]] = []

    for c in cases:
        if "error" in c:
            continue
        res = compute_image_metrics(c.get("answer", ""), c.get("contexts") or [])
        if res["image_grounding_rate"] is not None:
            grounding_vals.append(res["image_grounding_rate"])
        hallucination_vals.append(res["has_image_hallucination"])
        empty_block_vals.append(res["empty_image_block"])
        if res["hallucinated_urls"] or res["empty_image_block"] > 0:
            findings.append({
                "id": c.get("id", ""),
                "hallucinated_urls": res["hallucinated_urls"],
                "empty_image_block": bool(res["empty_image_block"]),
            })

    return {
        "report": report_path,
        "n_checked": len(hallucination_vals),
        "n_with_images": len(grounding_vals),
        "image_grounding_rate": sum(grounding_vals) / len(grounding_vals) if grounding_vals else None,
        "image_hallucination_rate": sum(hallucination_vals) / len(hallucination_vals) if hallucination_vals else None,
        "empty_image_block_rate": sum(empty_block_vals) / len(empty_block_vals) if empty_block_vals else None,
        "findings": findings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="历史评测报告离线图片幻觉审计")
    parser.add_argument("--report", required=True, help="评测报告 JSON 路径")
    args = parser.parse_args()

    res = audit_report_images(args.report)
    print(f"报告：{res['report']}")
    print(f"已检查用例：{res['n_checked']} 条（含图回答：{res['n_with_images']} 条）")
    g = "-" if res["image_grounding_rate"] is None else f"{res['image_grounding_rate']:.1%}"
    h = "-" if res["image_hallucination_rate"] is None else f"{res['image_hallucination_rate']:.1%}"
    e = "-" if res["empty_image_block_rate"] is None else f"{res['empty_image_block_rate']:.1%}"
    print(f"图片溯源率：{g} | 图片幻觉率：{h} | 空【图片】块率：{e}")
    if res["findings"]:
        print("异常明细：")
        for f in res["findings"]:
            if f["hallucinated_urls"]:
                print(f"  - [{f['id']}] 未溯源图片链接：{f['hallucinated_urls']}")
            if f["empty_image_block"]:
                print(f"  - [{f['id']}] 输出了空的【图片】区块")
    else:
        print("未发现图片幻觉或空【图片】区块。")


if __name__ == "__main__":
    main()
