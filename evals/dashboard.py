"""零依赖交互式 HTML 评测看板生成器（100% 离线，原生 SVG 图表，无外网 CDN）。

用法（仓库根目录）：
    python -m evals.dashboard
    python -m evals.dashboard --out evals/reports/dashboard.html

自动更新：evals/report.py 的 write_report() 会在每次落盘新报告后自动调用
build_dashboard() 刷新看板，浏览器按 F5 即可看到最新增量结果。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals import config
from evals.business_metrics import compute_image_metrics
from evals.retrieval_metrics import is_refusal_answer

_MAX_CONTEXT_PREVIEW_CHARS = 1200


def _short_set_name(golden_set: str) -> str:
    if not golden_set:
        return "unknown"
    return Path(golden_set.replace("\\", "/")).stem


def _normalize_report(path: Path) -> dict[str, Any] | None:
    """读取单份报告 JSON 并做向后兼容补齐，供前端离线看板统一渲染。"""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict) or "cases" not in raw:
        return None

    meta = dict(raw.get("meta") or {})
    summary = dict(raw.get("summary") or {})
    gate_only = bool(meta.get("gate_only"))
    cases_out: list[dict[str, Any]] = []

    img_grounding_vals: list[float] = []
    img_hall_vals: list[float] = []
    img_empty_vals: list[float] = []
    refusal_vals: list[float] = []
    ans_rel_vals: list[float] = []

    for c in raw.get("cases") or []:
        tags = list(c.get("tags") or [])
        ret = dict(c.get("retrieval") or {})
        if ret.get("recall_at_all") is None and ret.get("recall_at_k") is not None:
            ret["recall_at_all"] = ret["recall_at_k"]
        rag = dict(c.get("ragas") or {})

        # 离线补算图片幻觉校验（早期报告若无 contexts 则不误算）
        img_check = c.get("image_check")
        if img_check is None and not gate_only and "error" not in c and "contexts" in c and "answer" in c:
            img_check = compute_image_metrics(c.get("answer", ""), c.get("contexts") or [])
        if img_check:
            if img_check.get("image_grounding_rate") is not None:
                img_grounding_vals.append(float(img_check["image_grounding_rate"]))
            if img_check.get("has_image_hallucination") is not None:
                img_hall_vals.append(float(img_check["has_image_hallucination"]))
            if img_check.get("empty_image_block") is not None:
                img_empty_vals.append(float(img_check["empty_image_block"]))

        # 离线补算 unanswerable 拒答正确性
        refusal_correct = c.get("refusal_correct")
        if refusal_correct is None and "unanswerable" in tags and "error" not in c and "answer" in c:
            refusal_correct = 1.0 if is_refusal_answer(c.get("answer", "")) else 0.0
        if refusal_correct is not None:
            refusal_vals.append(float(refusal_correct))

        if "unanswerable" not in tags and rag.get("answer_relevancy") is not None:
            ans_rel_vals.append(float(rag["answer_relevancy"]))

        contexts = [str(ctx)[:_MAX_CONTEXT_PREVIEW_CHARS] for ctx in (c.get("contexts") or [])]
        cases_out.append({
            "id": c.get("id", ""),
            "question": c.get("question", ""),
            "tags": tags,
            "retrieval": ret,
            "ragas": rag,
            "image_check": img_check,
            "gate": c.get("gate"),
            "gate_action": c.get("gate_action"),
            "item_names": c.get("item_names") or [],
            "refusal_correct": refusal_correct,
            "answer": c.get("answer", ""),
            "contexts": contexts,
            "n_contexts": c.get("n_contexts", len(contexts)),
            "elapsed_s": c.get("elapsed_s"),
            "error": c.get("error"),
        })

    # 补齐 summary 字段（兼容旧报告）
    if summary.get("recall_at_all") is None and summary.get("recall_at_k") is not None:
        summary["recall_at_all"] = summary["recall_at_k"]
    if summary.get("answerable_ragas_answer_relevancy") is None and ans_rel_vals:
        summary["answerable_ragas_answer_relevancy"] = sum(ans_rel_vals) / len(ans_rel_vals)
    if summary.get("refusal_accuracy") is None and refusal_vals:
        summary["refusal_accuracy"] = sum(refusal_vals) / len(refusal_vals)
    if summary.get("image_grounding_rate") is None and img_grounding_vals:
        summary["image_grounding_rate"] = sum(img_grounding_vals) / len(img_grounding_vals)
    if summary.get("image_hallucination_rate") is None and img_hall_vals:
        summary["image_hallucination_rate"] = sum(img_hall_vals) / len(img_hall_vals)
    if summary.get("empty_image_block_rate") is None and img_empty_vals:
        summary["empty_image_block_rate"] = sum(img_empty_vals) / len(img_empty_vals)

    ts = meta.get("timestamp") or path.stem.replace("run_", "")
    set_name = _short_set_name(meta.get("golden_set", ""))
    n_total = len(cases_out)
    kind = "消歧门控" if gate_only else ("合成集" if "synthetic" in set_name else f"{n_total}题")

    return {
        "file": path.name,
        "label": f"[{kind}] {set_name} | {ts}",
        "timestamp": ts,
        "set_name": set_name,
        "n_total": n_total,
        "gate_only": gate_only,
        "meta": meta,
        "summary": summary,
        "cases": cases_out,
    }


def collect_reports(reports_dir: Path | None = None) -> list[dict[str, Any]]:
    """扫描 reports_dir 下全部 run_*.json（按文件名倒序，最新在前）。"""
    rdir = reports_dir or config.REPORTS_DIR
    if not rdir.exists():
        return []
    reports: list[dict[str, Any]] = []
    for p in sorted(rdir.glob("run_*.json"), reverse=True):
        norm = _normalize_report(p)
        if norm is not None:
            reports.append(norm)
    return reports


def build_dashboard(
    reports_dir: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """生成独立的零依赖交互式 HTML 评测看板，返回输出路径。"""
    rdir = reports_dir or config.REPORTS_DIR
    rdir.mkdir(parents=True, exist_ok=True)
    target = out_path or (rdir / "dashboard.html")

    reports = collect_reports(rdir)
    payload = {
        "reports": reports,
        "gate_config": {
            "max_drop": config.EVAL_GATE_MAX_DROP,
            "case_delta": config.EVAL_REGRESSION_CASE_DELTA,
            "min_thresholds": config.EVAL_GATE_MIN_THRESHOLDS,
            "max_thresholds": config.EVAL_GATE_MAX_THRESHOLDS,
        },
    }
    # 防止 JSON 内出现 </script> 截断 HTML script 标签
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__DASHBOARD_DATA__", data_json)
    target.write_text(html, encoding="utf-8")
    return target


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>掌柜智库 RAG 评测可视化看板</title>
<style>
  :root {
    --bg: #f6f8fb;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --primary: #2563eb;
    --primary-soft: #eff6ff;
    --base-bar: #94a3b8;
    --good: #16a34a;
    --good-bg: #dcfce7;
    --bad: #dc2626;
    --bad-bg: #fee2e2;
    --warn: #d97706;
    --warn-bg: #fef3c7;
    --shadow: 0 1px 3px rgba(15, 23, 42, .06), 0 1px 2px rgba(15, 23, 42, .04);
  }
  [data-theme="dark"] {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1f2937;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --primary: #3b82f6;
    --primary-soft: #1e3a5f;
    --base-bar: #64748b;
    --good: #4ade80;
    --good-bg: #052e16;
    --bad: #f87171;
    --bad-bg: #450a0a;
    --warn: #fbbf24;
    --warn-bg: #451a03;
    --shadow: 0 1px 3px rgba(0, 0, 0, .35);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px 24px 48px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.5;
  }
  .container { max-width: 1360px; margin: 0 auto; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 18px; box-shadow: var(--shadow); margin-bottom: 16px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { font-size: 18px; margin: 0; font-weight: 700; }
  .pill {
    font-size: 12px; padding: 2px 8px; border-radius: 999px;
    background: var(--primary-soft); color: var(--primary); font-weight: 600;
  }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .control-group { display: flex; align-items: center; gap: 6px; }
  .control-group label { font-size: 12px; color: var(--muted); font-weight: 600; }
  select, input[type="search"], button {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 13px; outline: none;
  }
  select:focus, input:focus { border-color: var(--primary); }
  button { cursor: pointer; font-weight: 500; }
  button:hover { border-color: var(--primary); }

  .gate-banner {
    border-radius: 12px; padding: 12px 16px; margin-bottom: 16px;
    border: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px;
  }
  .gate-banner.pass { background: var(--good-bg); border-color: var(--good); }
  .gate-banner.fail { background: var(--bad-bg); border-color: var(--bad); }
  .gate-title { font-weight: 700; font-size: 14px; display: flex; align-items: center; gap: 8px; }
  .gate-banner.pass .gate-title { color: var(--good); }
  .gate-banner.fail .gate-title { color: var(--bad); }
  .gate-list { margin: 0; padding-left: 20px; font-size: 13px; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }
  .kpi-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; box-shadow: var(--shadow);
  }
  .kpi-label { font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 6px; }
  .kpi-row { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
  .kpi-value { font-size: 26px; font-weight: 700; letter-spacing: -0.02em; }
  .delta-badge { font-size: 12px; font-weight: 600; padding: 2px 7px; border-radius: 999px; }
  .delta-badge.improved { background: var(--good-bg); color: var(--good); }
  .delta-badge.regressed { background: var(--bad-bg); color: var(--bad); }
  .delta-badge.unchanged { background: var(--surface-2); color: var(--muted); }
  .kpi-sub { font-size: 11px; color: var(--muted); margin-top: 4px; }

  .charts-grid {
    display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; margin-bottom: 16px;
  }
  @media (max-width: 960px) { .charts-grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; box-shadow: var(--shadow); margin-bottom: 16px;
  }
  .card-header {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 12px; flex-wrap: wrap;
  }
  .card-header h2 { margin: 0; font-size: 15px; font-weight: 700; }
  .legend { display: flex; gap: 12px; font-size: 12px; color: var(--muted); align-items: center; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 4px; }

  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 960px) { .two-col { grid-template-columns: 1fr; } }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td {
    text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  th { color: var(--muted); font-weight: 600; font-size: 12px; background: var(--surface-2); }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover { background: var(--primary-soft); }
  tr.selected { background: var(--primary-soft); outline: 1px solid var(--primary); }
  .table-wrap { overflow-x: auto; }

  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface-2); cursor: pointer;
  }
  .chip.active { background: var(--primary); color: #fff; border-color: var(--primary); }
  .tag-pill {
    display: inline-block; font-size: 11px; padding: 1px 6px; border-radius: 6px;
    background: var(--surface-2); color: var(--muted); margin-right: 3px;
  }
  .score-good { color: var(--good); font-weight: 600; }
  .score-bad { color: var(--bad); font-weight: 600; }
  .score-warn { color: var(--warn); font-weight: 600; }

  .detail-panel {
    margin-top: 14px; border: 1px solid var(--primary); border-radius: 10px;
    padding: 14px 16px; background: var(--surface-2); display: none;
  }
  .detail-panel.open { display: block; }
  .detail-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 10px; }
  @media (max-width: 960px) { .detail-grid { grid-template-columns: 1fr; } }
  .detail-box {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; max-height: 300px; overflow-y: auto; white-space: pre-wrap;
    word-break: break-word; font-size: 13px;
  }
  .hall-url {
    background: var(--bad-bg); color: var(--bad); padding: 1px 5px;
    border-radius: 4px; font-weight: 700; text-decoration: underline wavy var(--bad);
  }
  .empty-state { text-align: center; padding: 36px; color: var(--muted); }
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="brand">
      <h1>掌柜智库 RAG 评测看板</h1>
      <span class="pill" id="report-count-pill">0 份报告</span>
      <span class="pill">100% 离线</span>
    </div>
    <div class="controls">
      <div class="control-group">
        <label for="current-select">Current</label>
        <select id="current-select"></select>
      </div>
      <div class="control-group">
        <label for="baseline-select">Baseline</label>
        <select id="baseline-select"></select>
      </div>
      <button id="theme-btn" type="button">切换深色</button>
    </div>
  </div>

  <div id="gate-banner" class="gate-banner pass"></div>
  <div id="kpi-grid" class="kpi-grid"></div>

  <div class="charts-grid">
    <div class="card" style="margin-bottom:0">
      <div class="card-header">
        <h2>Baseline vs Current 核心指标对比</h2>
        <div class="legend">
          <span><span class="dot" style="background:var(--base-bar)"></span>Baseline</span>
          <span><span class="dot" style="background:var(--primary)"></span>Current</span>
        </div>
      </div>
      <div id="bar-chart"></div>
    </div>
    <div class="card" style="margin-bottom:0">
      <div class="card-header">
        <h2>同评测集历史趋势</h2>
        <div class="legend" id="trend-legend"></div>
      </div>
      <div id="trend-chart"></div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="card-header"><h2>按标签分桶汇总（By Tag）</h2></div>
      <div class="table-wrap" id="tag-table"></div>
    </div>
    <div class="card">
      <div class="card-header">
        <h2>退化用例清单（Regression Cases）</h2>
        <span class="pill" id="reg-count-pill">0 项</span>
      </div>
      <div class="table-wrap" id="reg-table"></div>
    </div>
  </div>

  <div class="card">
    <div class="card-header">
      <h2>逐题明细与下钻排查（点击任意行查看全文与伪造链接高亮）</h2>
      <div class="controls">
        <div class="chips" id="filter-chips"></div>
        <input type="search" id="search-input" placeholder="搜索题号 / 问题 / 回答..." />
      </div>
    </div>
    <div class="table-wrap" id="cases-table"></div>
    <div id="detail-panel" class="detail-panel"></div>
  </div>
</div>

<script>
const PAYLOAD = __DASHBOARD_DATA__;
const REPORTS = PAYLOAD.reports || [];
const GATE_CFG = PAYLOAD.gate_config || { max_drop: 0.02, case_delta: 0.1, min_thresholds: {}, max_thresholds: {} };

const METRICS_DEF = [
  { key: "recall_at_all", label: "Recall@all", lowerBetter: false },
  { key: "mrr", label: "MRR", lowerBetter: false },
  { key: "ragas_faithfulness", label: "忠实度", lowerBetter: false },
  { key: "answerable_ragas_answer_relevancy", label: "相关性(可答)", lowerBetter: false },
  { key: "ragas_context_precision", label: "上下文精确率", lowerBetter: false },
  { key: "ragas_context_recall", label: "上下文召回率", lowerBetter: false },
  { key: "refusal_accuracy", label: "拒答准确率", lowerBetter: false },
  { key: "image_hallucination_rate", label: "图片幻觉率", lowerBetter: true },
  { key: "gate_accuracy", label: "消歧门控准确率", lowerBetter: false },
  { key: "false_block_rate", label: "消歧误拦截率", lowerBetter: true },
];

const state = {
  curIdx: 0,
  baseIdx: -1,
  filter: "all",
  search: "",
  selectedCaseId: null,
};

function fmt(v) { return (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(3); }
function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function mean(arr) {
  const vals = arr.filter(v => v !== null && v !== undefined && !Number.isNaN(v)).map(Number);
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
}

function getMetric(report, key) {
  if (!report) return null;
  const s = report.summary || {};
  if (s[key] !== null && s[key] !== undefined) return Number(s[key]);
  if (key === "recall_at_all" && s.recall_at_k !== undefined) return Number(s.recall_at_k);
  return null;
}

function computeRegressions(base, cur) {
  if (!base || !cur) return [];
  const baseById = Object.fromEntries((base.cases || []).map(c => [c.id, c]));
  const thr = GATE_CFG.case_delta || 0.10;
  const regs = [];
  const fields = [
    ["Recall@all", c => c.retrieval?.recall_at_all ?? c.retrieval?.recall_at_k],
    ["MRR", c => c.retrieval?.mrr],
    ["忠实度", c => c.ragas?.faithfulness],
    ["相关性", c => c.ragas?.answer_relevancy],
    ["精确率", c => c.ragas?.context_precision],
    ["召回率", c => c.ragas?.context_recall],
  ];
  for (const c of (cur.cases || [])) {
    const b = baseById[c.id];
    if (!b) continue;
    for (const [label, getter] of fields) {
      const bv = getter(b), cv = getter(c);
      if (bv === null || bv === undefined || cv === null || cv === undefined) continue;
      const d = Number(cv) - Number(bv);
      if (d <= -thr) regs.push({ id: c.id, metric: label, baseline: Number(bv), current: Number(cv), delta: d });
    }
    const bh = b.image_check?.has_image_hallucination, ch = c.image_check?.has_image_hallucination;
    if (bh !== undefined && ch !== undefined && Number(ch) > Number(bh)) {
      regs.push({ id: c.id, metric: "图片幻觉", baseline: Number(bh), current: Number(ch), delta: Number(ch) - Number(bh) });
    }
    const bg = b.gate?.gate_correct, cg = c.gate?.gate_correct;
    if (bg !== undefined && cg !== undefined && Number(cg) < Number(bg)) {
      regs.push({ id: c.id, metric: "消歧门控", baseline: Number(bg), current: Number(cg), delta: Number(cg) - Number(bg) });
    }
  }
  regs.sort((a, b) => a.delta - b.delta);
  return regs;
}

function evaluateGate(base, cur) {
  const failures = [];
  let checked = 0;
  const mins = GATE_CFG.min_thresholds || {};
  const maxs = GATE_CFG.max_thresholds || {};
  const maxDrop = GATE_CFG.max_drop ?? 0.02;
  const labelMap = Object.fromEntries(METRICS_DEF.map(m => [m.key, m]));

  for (const [k, floor] of Object.entries(mins)) {
    const v = getMetric(cur, k);
    if (v === null) continue;
    checked++;
    if (v + 1e-9 < floor) failures.push(`[绝对底线未达标] ${(labelMap[k]?.label || k)} = ${v.toFixed(3)} < ${floor.toFixed(3)}`);
  }
  for (const [k, ceil] of Object.entries(maxs)) {
    const v = getMetric(cur, k);
    if (v === null) continue;
    checked++;
    if (v - 1e-9 > ceil) failures.push(`[绝对上限超标] ${(labelMap[k]?.label || k)} = ${v.toFixed(3)} > ${ceil.toFixed(3)}`);
  }
  if (base) {
    const coreKeys = new Set([...Object.keys(mins), ...Object.keys(maxs)]);
    for (const k of coreKeys) {
      const bv = getMetric(base, k), cv = getMetric(cur, k);
      if (bv === null || cv === null) continue;
      checked++;
      const lowerBetter = !!labelMap[k]?.lowerBetter;
      const deg = lowerBetter ? (cv - bv) : (bv - cv);
      if (deg - 1e-9 > maxDrop) {
        failures.push(`[相对基线回退超限] ${(labelMap[k]?.label || k)}: ${bv.toFixed(3)} → ${cv.toFixed(3)}（恶化 ${deg.toFixed(3)} > 容忍 ${maxDrop.toFixed(3)}）`);
      }
    }
  }
  return { passed: failures.length === 0, checked, failures };
}

function renderGate(base, cur) {
  const g = evaluateGate(base, cur);
  const el = document.getElementById("gate-banner");
  el.className = "gate-banner " + (g.passed ? "pass" : "fail");
  if (g.passed) {
    el.innerHTML = `<div class="gate-title">✅ 质量门禁：PASS（通过）</div><div style="font-size:12px">全部 ${g.checked} 项绝对底线与相对基线检查通过（最大允许回退 ${GATE_CFG.max_drop}）。</div>`;
  } else {
    el.innerHTML = `<div class="gate-title">❌ 质量门禁：FAIL（阻断，共 ${g.failures.length} 项不达标）</div>` +
      `<ul class="gate-list">${g.failures.map(f => `<li>${esc(f)}</li>`).join("")}</ul>`;
  }
}

function renderKpis(base, cur) {
  const keys = cur.gate_only
    ? ["gate_accuracy", "false_block_rate", "false_pass_rate", "item_match_rate"]
    : ["recall_at_all", "mrr", "ragas_faithfulness", "answerable_ragas_answer_relevancy", "refusal_accuracy", "image_hallucination_rate"];
  const metaMap = Object.fromEntries(METRICS_DEF.map(m => [m.key, m]));
  metaMap.false_pass_rate = { label: "消歧误放行率", lowerBetter: true };
  metaMap.item_match_rate = { label: "商品名命中率", lowerBetter: false };

  const cards = keys.map(k => {
    const info = metaMap[k] || { label: k, lowerBetter: false };
    const cv = getMetric(cur, k), bv = getMetric(base, k);
    let badge = "";
    if (cv !== null && bv !== null) {
      const d = cv - bv;
      let cls = "unchanged";
      if (Math.abs(d) >= 1e-4) cls = (info.lowerBetter ? d < 0 : d > 0) ? "improved" : "regressed";
      badge = `<span class="delta-badge ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(3)}</span>`;
    }
    const sub = bv !== null ? `Baseline: ${bv.toFixed(3)}` : (info.lowerBetter ? "越低越好" : "越高越好");
    return `<div class="kpi-card">
      <div class="kpi-label">${esc(info.label)}</div>
      <div class="kpi-row"><span class="kpi-value">${fmt(cv)}</span>${badge}</div>
      <div class="kpi-sub">${esc(sub)}</div>
    </div>`;
  });
  document.getElementById("kpi-grid").innerHTML = cards.join("");
}

function renderBarChart(base, cur) {
  const items = METRICS_DEF.filter(m => getMetric(cur, m.key) !== null || getMetric(base, m.key) !== null);
  const el = document.getElementById("bar-chart");
  if (!items.length) { el.innerHTML = `<div class="empty-state">暂无可绘制指标</div>`; return; }

  const W = 580, H = 250, padL = 38, padR = 12, padT = 22, padB = 58;
  const chartW = W - padL - padR, chartH = H - padT - padB;
  const groupW = chartW / items.length;
  const barW = Math.min(22, groupW * 0.34);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img">`;
  for (let i = 0; i <= 4; i++) {
    const y = padT + chartH * (1 - i * 0.25);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3,3" />`;
    svg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--muted)">${(i * 0.25).toFixed(2)}</text>`;
  }
  items.forEach((m, idx) => {
    const cx = padL + idx * groupW + groupW / 2;
    const bv = getMetric(base, m.key), cv = getMetric(cur, m.key);
    if (bv !== null) {
      const h = Math.max(0, Math.min(1, bv)) * chartH;
      const x = cx - barW - 2, y = padT + chartH - h;
      svg += `<rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="3" fill="var(--base-bar)"><title>${m.label} Baseline: ${bv.toFixed(3)}</title></rect>`;
    }
    if (cv !== null) {
      const h = Math.max(0, Math.min(1, cv)) * chartH;
      const x = bv !== null ? cx + 2 : cx - barW / 2, y = padT + chartH - h;
      const fill = m.lowerBetter && cv > 0.1 ? "var(--bad)" : "var(--primary)";
      svg += `<rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="3" fill="${fill}"><title>${m.label} Current: ${cv.toFixed(3)}</title></rect>`;
      svg += `<text x="${x + barW / 2}" y="${y - 4}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--text)">${cv.toFixed(2)}</text>`;
    }
    const shortLabel = m.label.length > 6 ? m.label.slice(0, 6) : m.label;
    svg += `<text x="${cx}" y="${H - padB + 16}" text-anchor="middle" font-size="10" fill="var(--muted)" transform="rotate(-18 ${cx} ${H - padB + 16})">${esc(shortLabel)}</text>`;
  });
  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderTrendChart(cur) {
  const el = document.getElementById("trend-chart");
  const legEl = document.getElementById("trend-legend");
  const sameSet = REPORTS
    .filter(r => r.set_name === cur.set_name && r.gate_only === cur.gate_only && r.n_total >= Math.min(10, cur.n_total))
    .slice(0, 8)
    .reverse();
  if (sameSet.length < 2) {
    legEl.innerHTML = "";
    el.innerHTML = `<div class="empty-state">同评测集（${esc(cur.set_name)}）历史全量报告少于 2 份，暂不绘制趋势线</div>`;
    return;
  }
  const series = cur.gate_only
    ? [
        { key: "gate_accuracy", label: "门控准确率", color: "#2563eb" },
        { key: "false_block_rate", label: "误拦截率", color: "#dc2626" },
      ]
    : [
        { key: "recall_at_all", label: "Recall@all", color: "#2563eb" },
        { key: "ragas_faithfulness", label: "忠实度", color: "#16a34a" },
        { key: "answerable_ragas_answer_relevancy", label: "相关性", color: "#d97706" },
        { key: "image_hallucination_rate", label: "图幻觉率", color: "#dc2626" },
      ];
  legEl.innerHTML = series.map(s => `<span><span class="dot" style="background:${s.color}"></span>${s.label}</span>`).join("");

  const W = 500, H = 250, padL = 38, padR = 16, padT = 18, padB = 46;
  const chartW = W - padL - padR, chartH = H - padT - padB;
  const stepX = chartW / Math.max(1, sameSet.length - 1);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
  for (let i = 0; i <= 4; i++) {
    const y = padT + chartH * (1 - i * 0.25);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3,3" />`;
    svg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--muted)">${(i * 0.25).toFixed(2)}</text>`;
  }
  sameSet.forEach((r, idx) => {
    const x = padL + idx * stepX;
    const tLabel = r.timestamp.slice(4, 8) + "_" + r.timestamp.slice(9, 13);
    svg += `<text x="${x}" y="${H - 18}" text-anchor="middle" font-size="10" fill="var(--muted)">${esc(tLabel)}</text>`;
  });
  for (const s of series) {
    const pts = [];
    sameSet.forEach((r, idx) => {
      const v = getMetric(r, s.key);
      if (v === null) return;
      const x = padL + idx * stepX;
      const y = padT + chartH * (1 - Math.max(0, Math.min(1, v)));
      pts.push({ x, y, v, ts: r.timestamp });
    });
    if (pts.length >= 2) {
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" />`;
    }
    for (const p of pts) {
      svg += `<circle cx="${p.x}" cy="${p.y}" r="3.5" fill="${s.color}"><title>${s.label} (${p.ts}): ${p.v.toFixed(3)}</title></circle>`;
    }
  }
  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderTagTable(cur) {
  const tagsSet = new Set();
  (cur.cases || []).forEach(c => (c.tags || []).forEach(t => tagsSet.add(t)));
  const tags = [...tagsSet].sort();
  if (!tags.length) {
    document.getElementById("tag-table").innerHTML = `<div class="empty-state">无标签数据</div>`;
    return;
  }
  const rows = tags.map(tag => {
    const bucket = cur.cases.filter(c => (c.tags || []).includes(tag));
    if (cur.gate_only) {
      return `<tr>
        <td><span class="tag-pill">${esc(tag)}</span></td><td>${bucket.length}</td>
        <td>${fmt(mean(bucket.map(c => c.gate?.gate_correct)))}</td>
        <td>${fmt(mean(bucket.map(c => c.gate?.false_block)))}</td>
        <td>${fmt(mean(bucket.map(c => c.gate?.false_pass)))}</td>
      </tr>`;
    }
    return `<tr>
      <td><span class="tag-pill">${esc(tag)}</span></td><td>${bucket.length}</td>
      <td>${fmt(mean(bucket.map(c => c.retrieval?.recall_at_all ?? c.retrieval?.recall_at_k)))}</td>
      <td>${fmt(mean(bucket.map(c => c.ragas?.faithfulness)))}</td>
      <td>${fmt(mean(bucket.map(c => c.ragas?.answer_relevancy)))}</td>
      <td>${fmt(mean(bucket.map(c => c.refusal_correct)))}</td>
      <td>${fmt(mean(bucket.map(c => c.image_check?.has_image_hallucination)))}</td>
    </tr>`;
  }).join("");
  const head = cur.gate_only
    ? "<tr><th>Tag</th><th>条数</th><th>门控准确率</th><th>误拦截率</th><th>误放行率</th></tr>"
    : "<tr><th>Tag</th><th>条数</th><th>Recall@all</th><th>忠实度</th><th>相关性</th><th>拒答准确率</th><th>图幻觉率</th></tr>";
  document.getElementById("tag-table").innerHTML = `<table><thead>${head}</thead><tbody>${rows}</tbody></table>`;
}

function renderRegTable(regs) {
  document.getElementById("reg-count-pill").textContent = `${regs.length} 项`;
  if (!regs.length) {
    document.getElementById("reg-table").innerHTML = `<div class="empty-state">未发现显著退化用例（或未选 Baseline）</div>`;
    return;
  }
  const rows = regs.slice(0, 15).map(r => `<tr class="clickable" data-cid="${esc(r.id)}">
    <td><strong>${esc(r.id)}</strong></td><td>${esc(r.metric)}</td>
    <td>${r.baseline.toFixed(3)}</td><td>${r.current.toFixed(3)}</td>
    <td class="score-bad">${r.delta >= 0 ? "+" : ""}${r.delta.toFixed(3)}</td>
  </tr>`).join("");
  document.getElementById("reg-table").innerHTML = `<table><thead><tr><th>ID</th><th>指标</th><th>Baseline</th><th>Current</th><th>Δ</th></tr></thead><tbody>${rows}</tbody></table>`;
  document.querySelectorAll("#reg-table tr.clickable").forEach(tr => {
    tr.onclick = () => { state.selectedCaseId = tr.dataset.cid; renderCases(getBase(), getCur(), regs); };
  });
}

function highlightAnswer(answer, hallUrls) {
  let html = esc(answer || "");
  for (const u of (hallUrls || [])) {
    const eu = esc(u);
    if (eu) html = html.split(eu).join(`<span class="hall-url" title="未在检索上下文中溯源的伪造链接">${eu}</span>`);
  }
  return html || "<span style='color:var(--muted)'>（空回答）</span>";
}

function renderCases(base, cur, regs) {
  const regIds = new Set(regs.map(r => r.id));
  const chips = [
    ["all", `全部 (${cur.cases.length})`],
    ["regressed", `仅看退化 (${regIds.size})`],
    ["img_hall", `仅看图片幻觉 (${cur.cases.filter(c => (c.image_check?.has_image_hallucination || 0) > 0).length})`],
    ["unanswerable", `仅看拒答题 (${cur.cases.filter(c => (c.tags || []).includes("unanswerable")).length})`],
  ];
  document.getElementById("filter-chips").innerHTML = chips.map(([k, lbl]) =>
    `<span class="chip ${state.filter === k ? "active" : ""}" data-f="${k}">${lbl}</span>`
  ).join("");
  document.querySelectorAll("#filter-chips .chip").forEach(el => {
    el.onclick = () => { state.filter = el.dataset.f; renderCases(base, cur, regs); };
  });

  const q = state.search.trim().toLowerCase();
  const filtered = cur.cases.filter(c => {
    if (state.filter === "regressed" && !regIds.has(c.id)) return false;
    if (state.filter === "img_hall" && !(c.image_check?.has_image_hallucination > 0)) return false;
    if (state.filter === "unanswerable" && !(c.tags || []).includes("unanswerable")) return false;
    if (q && !(c.id + " " + c.question + " " + c.answer).toLowerCase().includes(q)) return false;
    return true;
  });

  const head = cur.gate_only
    ? "<tr><th>ID</th><th>Tags</th><th>预期门控</th><th>实际门控</th><th>正确</th><th>确认商品名</th><th>耗时s</th></tr>"
    : "<tr><th>ID</th><th>Tags</th><th>Recall@all</th><th>MRR</th><th>忠实度</th><th>相关性</th><th>拒答</th><th>图幻觉</th><th>耗时s</th></tr>";
  const rows = filtered.map(c => {
    const sel = state.selectedCaseId === c.id ? "selected" : "";
    const tagsHtml = (c.tags || []).map(t => `<span class="tag-pill">${esc(t)}</span>`).join("") || "-";
    if (cur.gate_only) {
      const ok = c.gate?.gate_correct;
      const cls = ok === 1 ? "score-good" : (ok === 0 ? "score-bad" : "");
      return `<tr class="clickable ${sel}" data-cid="${esc(c.id)}">
        <td><strong>${esc(c.id)}</strong></td><td>${tagsHtml}</td>
        <td>${esc(c.gate?.expected_gate || "-")}</td><td>${esc(c.gate?.actual_gate || c.gate_action || "-")}</td>
        <td class="${cls}">${fmt(ok)}</td><td>${esc((c.item_names || []).join("、") || "-")}</td><td>${c.elapsed_s ?? "-"}</td>
      </tr>`;
    }
    const ih = c.image_check?.has_image_hallucination;
    const ihCls = ih > 0 ? "score-bad" : (ih === 0 ? "score-good" : "");
    const fVal = c.ragas?.faithfulness;
    const fCls = fVal !== null && fVal !== undefined ? (fVal >= 0.85 ? "score-good" : "score-bad") : "";
    return `<tr class="clickable ${sel}" data-cid="${esc(c.id)}">
      <td><strong>${esc(c.id)}</strong>${regIds.has(c.id) ? ' <span class="score-bad">↓</span>' : ""}</td>
      <td>${tagsHtml}</td>
      <td>${fmt(c.retrieval?.recall_at_all ?? c.retrieval?.recall_at_k)}</td>
      <td>${fmt(c.retrieval?.mrr)}</td>
      <td class="${fCls}">${fmt(fVal)}</td>
      <td>${fmt(c.ragas?.answer_relevancy)}</td>
      <td>${fmt(c.refusal_correct)}</td>
      <td class="${ihCls}">${ih > 0 ? "⚠ 幻觉" : (ih === 0 ? "✓ 正常" : "-")}</td>
      <td>${c.elapsed_s ?? "-"}</td>
    </tr>`;
  }).join("");

  document.getElementById("cases-table").innerHTML = filtered.length
    ? `<table><thead>${head}</thead><tbody>${rows}</tbody></table>`
    : `<div class="empty-state">当前筛选条件下无匹配用例</div>`;

  document.querySelectorAll("#cases-table tr.clickable").forEach(tr => {
    tr.onclick = () => {
      state.selectedCaseId = state.selectedCaseId === tr.dataset.cid ? null : tr.dataset.cid;
      renderCases(base, cur, regs);
    };
  });

  const panel = document.getElementById("detail-panel");
  const target = cur.cases.find(c => c.id === state.selectedCaseId);
  if (!target) { panel.className = "detail-panel"; panel.innerHTML = ""; return; }

  const hallUrls = target.image_check?.hallucinated_urls || [];
  const ctxHtml = (target.contexts || []).length
    ? target.contexts.map((t, i) => `<div><strong>[Chunk ${i + 1}]</strong>\n${esc(t)}</div>`).join("<hr style='border:none;border-top:1px dashed var(--border);margin:8px 0'>")
    : "<span style='color:var(--muted)'>（无检索上下文，可能被前置消歧拦截或为早期未存 contexts 报告）</span>";
  const hallBanner = hallUrls.length
    ? `<div style="margin-top:8px;color:var(--bad);font-weight:600">⚠ 检测到 ${hallUrls.length} 条未溯源伪造图片 URL：${hallUrls.map(u => `<span class="hall-url">${esc(u)}</span>`).join(" ")}</div>`
    : (target.image_check?.empty_image_block ? `<div style="margin-top:8px;color:var(--warn);font-weight:600">⚠ 输出了空的【图片】区块</div>` : "");

  panel.className = "detail-panel open";
  panel.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center">
      <div><strong>[${esc(target.id)}]</strong> ${esc(target.question)}</div>
      <button type="button" id="close-detail-btn">收起</button>
    </div>
    ${hallBanner}
    <div class="detail-grid">
      <div>
        <div class="kpi-label">模型回答（伪造图片链接自动标红）</div>
        <div class="detail-box">${highlightAnswer(target.answer, hallUrls)}</div>
      </div>
      <div>
        <div class="kpi-label">检索上下文（共 ${target.n_contexts ?? (target.contexts || []).length} 块）</div>
        <div class="detail-box">${ctxHtml}</div>
      </div>
    </div>`;
  document.getElementById("close-detail-btn").onclick = () => { state.selectedCaseId = null; renderCases(base, cur, regs); };
}

function getCur() { return REPORTS[state.curIdx] || null; }
function getBase() { return state.baseIdx >= 0 ? REPORTS[state.baseIdx] : null; }

function renderAll() {
  const cur = getCur(), base = getBase();
  if (!cur) {
    document.getElementById("gate-banner").innerHTML = "暂无评测报告 JSON，请先运行 python -m evals.runner";
    return;
  }
  const regs = computeRegressions(base, cur);
  renderGate(base, cur);
  renderKpis(base, cur);
  renderBarChart(base, cur);
  renderTrendChart(cur);
  renderTagTable(cur);
  renderRegTable(regs);
  renderCases(base, cur, regs);
}

function init() {
  document.getElementById("report-count-pill").textContent = `${REPORTS.length} 份报告`;
  const curSel = document.getElementById("current-select");
  const baseSel = document.getElementById("baseline-select");
  curSel.innerHTML = REPORTS.map((r, i) => `<option value="${i}">${esc(r.label)}</option>`).join("");
  baseSel.innerHTML = `<option value="-1">（不对比基线）</option>` +
    REPORTS.map((r, i) => `<option value="${i}">${esc(r.label)}</option>`).join("");

  // 智能默认选中：最新全量报告(>=15题)作为 Current，上一份同评测集全量报告作为 Baseline
  const fullIdxs = REPORTS.map((r, i) => ({ r, i })).filter(x => x.r.n_total >= 15 && !x.r.gate_only);
  if (fullIdxs.length >= 1) {
    state.curIdx = fullIdxs[0].i;
    const prevSame = fullIdxs.slice(1).find(x => x.r.set_name === fullIdxs[0].r.set_name);
    state.baseIdx = prevSame ? prevSame.i : (fullIdxs.length >= 2 ? fullIdxs[1].i : -1);
  } else {
    state.curIdx = 0;
    state.baseIdx = REPORTS.length >= 2 ? 1 : -1;
  }
  curSel.value = String(state.curIdx);
  baseSel.value = String(state.baseIdx);

  curSel.onchange = () => { state.curIdx = Number(curSel.value); state.selectedCaseId = null; renderAll(); };
  baseSel.onchange = () => { state.baseIdx = Number(baseSel.value); renderAll(); };
  document.getElementById("search-input").oninput = e => { state.search = e.target.value; renderCases(getBase(), getCur(), computeRegressions(getBase(), getCur())); };
  document.getElementById("theme-btn").onclick = () => {
    const root = document.documentElement;
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    document.getElementById("theme-btn").textContent = next === "dark" ? "切换浅色" : "切换深色";
  };
  renderAll();
}
init();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="生成零依赖交互式 HTML 评测看板")
    parser.add_argument("--reports-dir", default=str(config.REPORTS_DIR), help="报告 JSON 目录")
    parser.add_argument("--out", default=None, help="输出 HTML 路径（默认 <reports-dir>/dashboard.html）")
    args = parser.parse_args()

    rdir = Path(args.reports_dir)
    out = Path(args.out) if args.out else None
    target = build_dashboard(reports_dir=rdir, out_path=out)
    print(f"评测看板已生成（零依赖纯离线）：{target}")


if __name__ == "__main__":
    main()
