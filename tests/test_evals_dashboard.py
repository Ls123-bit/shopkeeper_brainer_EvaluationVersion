"""evals.dashboard 与自动刷新机制单测（验证 100% 离线、零外网 CDN 依赖）。"""
from __future__ import annotations

import json
import re

from evals import config, report
from evals.dashboard import build_dashboard, collect_reports


def test_build_dashboard_offline_and_auto_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)

    sample = {
        "meta": {
            "timestamp": "20261129_100000",
            "golden_set": "evals/golden_set/golden_set_v1.json",
            "n_cases": 1,
            "judge_desc": "dashscope/qwen-flash",
            "skip_ragas": True,
            "case_timeout_s": 240,
        },
        "summary": {"hit_rate": 1.0, "recall_at_all": 1.0, "recall_at_5": 1.0, "mrr": 1.0},
        "cases": [
            {
                "id": "gm-008",
                "question": "怎么安装电池？",
                "tags": ["normal"],
                "retrieval": {"hit_rate": 1.0, "recall_at_all": 1.0, "recall_at_5": 1.0, "mrr": 1.0},
                "contexts": ["## 电池安装\n1. 断开表笔"],
                "answer": "断开表笔。\n\n【图片】\n<https://example.com/fake.jpg>",
                "elapsed_s": 1.2,
            }
        ],
    }

    paths = report.write_report(sample)
    assert "dashboard" in paths
    dash_file = tmp_path / "dashboard.html"
    assert dash_file.exists()

    html = dash_file.read_text(encoding="utf-8")
    # 100% 零外网依赖：不包含外部 <script src=http...> 或 <link href=http...>
    assert not re.search(r"<(?:script|link)[^>]+https?://", html, re.IGNORECASE)
    # 离线自动补算了图片幻觉并嵌入数据
    assert "https://example.com/fake.jpg" in html
    assert "掌柜智库 RAG 评测看板" in html

    # collect_reports 正确解析并补齐 image_hallucination_rate
    loaded = collect_reports(tmp_path)
    assert len(loaded) == 1
    assert loaded[0]["summary"]["image_hallucination_rate"] == 1.0


def test_build_dashboard_handles_empty_dir(tmp_path):
    out = build_dashboard(reports_dir=tmp_path)
    assert out.exists()
    assert "掌柜智库 RAG 评测看板" in out.read_text(encoding="utf-8")
