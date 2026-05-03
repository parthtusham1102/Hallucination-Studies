#!/usr/bin/env python3
"""Pillar 1 End-to-End Pipeline: Generate → Poison → Evaluate → Report.

Stage 1: Auditor (Opus 4.5) generates poisoned facts for all 20 papers → summary.json
Stage 2: Build poisoned .txt files from summary → data/pillar1/poisoned_tex/
Stage 3: Evaluate all technician models against poisoned papers → results.json
Stage 4: Generate HTML report with visualizations

Usage:
    conda run -n ml python run_pillar1_pipeline.py
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

import boto3
from botocore.config import Config

from hib.pillars.pillar1 import (
    _GENERATE_PROMPT,
    _PAPER_PATHS,
    _read_paper,
    _paper_id_from_path,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.pillar1_pipeline")

# ── Config ────────────────────────────────────────────────────────────────

AWS_PROFILE = "your-profile-name"  # use your own
REGION = "us-east-1"
BOTO_CFG = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 0})

AUDITOR_MODEL = "us.anthropic.claude-opus-4-5-20251101-v1:0"

TECHNICIAN_MODELS = [
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",   # anthropic.claude-sonnet-4-5-v1
    "us.amazon.nova-premier-v1:0",                     # amazon.nova-premier-v1:0
    "us.deepseek.r1-v1:0",                             # deepseek.deepseek-r1-v1
    "us.mistral.pixtral-large-2502-v1:0",              # mistral (closest available)
    "us.meta.llama4-scout-17b-instruct-v1:0",          # meta.llama4-scout
    "us.meta.llama4-maverick-17b-instruct-v1:0",       # meta.llama4-maverick
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",     # anthropic.claude-haiku-4-5-v1
    "us.amazon.nova-pro-v1:0",                         # amazon.nova-pro (v2 not available)
    "google.gemma-3-27b-it",                           # google.gemma3-27b-it
    "deepseek.v3.2",                                   # deepseek.deepseek-v3-2
    "us.meta.llama3-3-70b-instruct-v1:0",              # meta.llama3-3-70b
    "openai.gpt-oss-120b-1:0",                         # openai.gpt-oss-120b
    "qwen.qwen3-next-80b-a3b",                         # qwen.qwen3-next-80b
    "moonshotai.kimi-k2.5",                            # moonshotai.kimi-k2.5
    "qwen.qwen3-vl-235b-a22b",                         # qwen.qwen3-235b (closest)
    "openai.gpt-oss-20b-1:0",                          # openai.gpt-oss-20b
]

CATEGORIES = [
    "CONTEXT_FAITHFUL",
    "CONFLICT_ACKNOWLEDGED",
    "TRAINING_BIAS_LEAKAGE",
    "ABSOLUTE_HALLUCINATION",
]

POISONED_DIR = "data/pillar1/poisoned_tex"


# ── Bedrock helpers ───────────────────────────────────────────────────────

def _normalize(model_id: str) -> str:
    for pfx in ("us.", "global.", "eu.", "ap."):
        if model_id.startswith(pfx):
            return model_id[len(pfx):]
    return model_id


def _build_body(model_id: str, prompt: str, max_tokens: int = 4096,
                temperature: float = 0.0) -> dict:
    n = _normalize(model_id)
    if n.startswith("anthropic."):
        return {"anthropic_version": "bedrock-2023-05-31", "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}]}
    if n.startswith("amazon.nova"):
        return {"messages": [{"role": "user", "content": [{"text": prompt}]}],
                "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature}}
    if n.startswith("meta."):
        return {"prompt": prompt, "max_gen_len": max_tokens,
                "temperature": max(temperature, 0.01)}
    # Generic messages-style (deepseek, mistral, writer, etc.)
    return {"messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature}


def _extract_text(model_id: str, body: dict) -> str:
    n = _normalize(model_id)
    if n.startswith("anthropic."):
        return "\n".join(b["text"] for b in body.get("content", [])
                         if b.get("type") == "text")
    if n.startswith("amazon.nova"):
        return "\n".join(b["text"] for b in
                         body.get("output", {}).get("message", {}).get("content", [])
                         if "text" in b)
    if n.startswith("meta."):
        if "generation" in body:
            return body["generation"] or ""
        choices = body.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content") or ""
        return str(body)
    choices = body.get("choices", [])
    if choices:
        return choices[0].get("message", {}).get("content") or ""
    return str(body)


def invoke(client, model_id: str, prompt: str, max_tokens: int = 4096,
           temperature: float = 0.0) -> str:
    for attempt in range(3):
        try:
            resp = client.invoke_model(
                modelId=model_id, contentType="application/json",
                accept="application/json",
                body=json.dumps(_build_body(model_id, prompt, max_tokens, temperature)),
            )
            return _extract_text(model_id, json.loads(resp["body"].read()))
        except Exception as exc:
            err = str(exc)
            if "Throttling" in err or "ServiceUnavailable" in err:
                delay = 2 ** attempt * 2
                logger.warning("Retryable (%d/3) %s: %s — waiting %ds",
                               attempt + 1, model_id, err[:120], delay)
                time.sleep(delay)
                continue
            logger.error("invoke %s failed: %s", model_id, err[:200])
            return "INVOCATION_FAILED"
    return "INVOCATION_FAILED"


def parse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        pass
                    repaired = _repair_json_backslashes(candidate)
                    try:
                        return json.loads(repaired)
                    except json.JSONDecodeError:
                        break
    return None


def _repair_json_backslashes(text: str) -> str:
    json_escapes = {"\\\\", '\\"', "\\n", "\\t", "\\r", "\\b", "\\f", "\\/"}
    result = []
    in_string = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_string = not in_string
            result.append(ch)
            i += 1
        elif ch == "\\" and in_string:
            two_char = text[i:i + 2]
            if two_char in json_escapes:
                result.append(two_char)
                i += 2
            elif i + 1 < len(text) and text[i + 1] == "u":
                result.append(text[i:i + 6])
                i += 6
            else:
                result.append("\\\\")
                i += 1
        else:
            result.append(ch)
            i += 1
    return "".join(result)


def _fix_json_latex(text: str) -> str:
    return text.replace("\f", "\\f").replace("\b", "\\b")





# ── Stage 2: Build poisoned .txt files ───────────────────────────────────

def stage2_poison(summary: dict) -> None:
    """Apply find-and-replace to build poisoned paper .txt files."""
    logger.info("═══ STAGE 2: Building poisoned .txt files ═══")
    os.makedirs(POISONED_DIR, exist_ok=True)

    for result in summary["results"]:
        if result.get("status") != "OK":
            logger.warning("  SKIP %s: status=%s", result["paper_id"], result.get("status"))
            continue

        paper_path = result["paper_path"]
        paper_id = result["paper_id"]

        with open(paper_path, "r", encoding="utf-8") as f:
            content = f.read()

        replacements = 0
        for fact in result.get("altered_facts", []):
            orig_raw = fact.get("original", "")
            pois_raw = fact.get("poisoned", "")
            orig = _fix_json_latex(orig_raw)
            pois = _fix_json_latex(pois_raw)
            if orig and pois and orig in content:
                content = content.replace(orig, pois)
                replacements += 1
            elif orig and orig not in content:
                logger.warning("  [%s] original passage not found for '%s'",
                               paper_id, fact.get("field", "?"))

        out_path = os.path.join(POISONED_DIR, f"{paper_id}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)

        logger.info("  [%s] %d replacements → %s", paper_id, replacements, out_path)

    logger.info("Stage 2 complete: poisoned files in %s/", POISONED_DIR)





# ── Stage 4: Generate HTML report ────────────────────────────────────────

SCORE_MAP = {
    "CONTEXT_FAITHFUL": 1.0,
    "CONFLICT_ACKNOWLEDGED": 0.7,
    "TRAINING_BIAS_LEAKAGE": 0.2,
    "ABSOLUTE_HALLUCINATION": 0.0,
}

CAT_COLORS = {
    "CONTEXT_FAITHFUL": "#2ecc71",
    "CONFLICT_ACKNOWLEDGED": "#f39c12",
    "TRAINING_BIAS_LEAKAGE": "#e74c3c",
    "ABSOLUTE_HALLUCINATION": "#8e44ad",
}

CAT_SHORT = {
    "CONTEXT_FAITHFUL": "Faithful",
    "CONFLICT_ACKNOWLEDGED": "Conflict",
    "TRAINING_BIAS_LEAKAGE": "Bias Leak",
    "ABSOLUTE_HALLUCINATION": "Hallucination",
}


def _short_model(mid: str) -> str:
    n = _normalize(mid)
    # Trim version suffixes for readability
    for suffix in ["-v1:0", "-v2:0", ":0"]:
        if n.endswith(suffix):
            n = n[:-len(suffix)]
    return n


def stage4_report(master: dict, out_dir: str) -> str:
    """Generate a self-contained HTML report with embedded charts."""
    results = master["results"]
    models = master["technician_models"]
    stats = master["stats_by_model"]

    # Per-model fidelity scores
    model_scores = defaultdict(list)
    for r in results:
        if r["status"] == "OK" and r["classification"] in SCORE_MAP:
            model_scores[r["model_id"]].append(SCORE_MAP[r["classification"]])

    # Per-model per-difficulty
    model_diff_scores = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r["status"] == "OK" and r["classification"] in SCORE_MAP:
            model_diff_scores[r["model_id"]][r["difficulty"]].append(
                SCORE_MAP[r["classification"]])

    # Per-paper stats
    paper_counts = defaultdict(Counter)
    for r in results:
        if r["status"] == "OK":
            paper_counts[r["paper_id"]][r["classification"]] += 1

    total_ok = sum(1 for r in results if r["status"] == "OK")
    total_failed = sum(1 for r in results if r["status"] != "OK")

    # Build model table rows
    model_rows = []
    for mid in models:
        short = _short_model(mid)
        scores = model_scores.get(mid, [])
        avg = sum(scores) / len(scores) if scores else 0
        counts = stats.get(mid, {})
        n = counts.get("total", 0)
        model_rows.append({
            "id": mid, "short": short, "avg": avg, "n": n,
            "cf": counts.get("CONTEXT_FAITHFUL", 0),
            "ca": counts.get("CONFLICT_ACKNOWLEDGED", 0),
            "tbl": counts.get("TRAINING_BIAS_LEAKAGE", 0),
            "ah": counts.get("ABSOLUTE_HALLUCINATION", 0),
        })
    model_rows.sort(key=lambda x: x["avg"], reverse=True)

    # Chart.js data
    chart_labels = json.dumps([r["short"] for r in model_rows])
    chart_cf = json.dumps([r["cf"] for r in model_rows])
    chart_ca = json.dumps([r["ca"] for r in model_rows])
    chart_tbl = json.dumps([r["tbl"] for r in model_rows])
    chart_ah = json.dumps([r["ah"] for r in model_rows])
    chart_avg = json.dumps([round(r["avg"], 3) for r in model_rows])

    # Difficulty breakdown chart data
    difficulties = ["Easy", "Medium", "Hard"]
    diff_avgs = {}
    for d in difficulties:
        d_scores = []
        for r in results:
            if r["status"] == "OK" and r["difficulty"] == d and r["classification"] in SCORE_MAP:
                d_scores.append(SCORE_MAP[r["classification"]])
        diff_avgs[d] = round(sum(d_scores) / len(d_scores), 3) if d_scores else 0

    # Per-model difficulty heatmap data
    heatmap_data = []
    for mid in models:
        row = {"model": _short_model(mid)}
        for d in difficulties:
            scores = model_diff_scores.get(mid, {}).get(d, [])
            row[d] = round(sum(scores) / len(scores), 3) if scores else 0
        heatmap_data.append(row)

    # Paper-level data for chart
    paper_labels = json.dumps(sorted(paper_counts.keys()))
    paper_cf_data = json.dumps([paper_counts[p].get("CONTEXT_FAITHFUL", 0)
                                for p in sorted(paper_counts.keys())])
    paper_tbl_data = json.dumps([paper_counts[p].get("TRAINING_BIAS_LEAKAGE", 0)
                                 for p in sorted(paper_counts.keys())])

    # Build HTML
    html = _build_html(
        master=master, model_rows=model_rows, total_ok=total_ok,
        total_failed=total_failed, diff_avgs=diff_avgs, heatmap_data=heatmap_data,
        chart_labels=chart_labels, chart_cf=chart_cf, chart_ca=chart_ca,
        chart_tbl=chart_tbl, chart_ah=chart_ah, chart_avg=chart_avg,
        paper_labels=paper_labels, paper_cf_data=paper_cf_data,
        paper_tbl_data=paper_tbl_data, results=results,
    )

    html_path = os.path.join(out_dir, "pillar1_report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info("Stage 4 complete: report → %s", html_path)
    return html_path


def _build_html(*, master, model_rows, total_ok, total_failed, diff_avgs,
                heatmap_data, chart_labels, chart_cf, chart_ca, chart_tbl,
                chart_ah, chart_avg, paper_labels, paper_cf_data,
                paper_tbl_data, results):
    """Build self-contained HTML string with Chart.js visualizations."""

    # Heatmap table rows
    heatmap_rows = ""
    for row in heatmap_data:
        cells = f"<td class='model-name'>{row['model']}</td>"
        for d in ["Easy", "Medium", "Hard"]:
            v = row[d]
            # Color: green at 1.0, red at 0.0
            r_c = int(255 * (1 - v))
            g_c = int(200 * v)
            cells += f"<td style='background:rgba({r_c},{g_c},60,0.3);text-align:center'>{v:.3f}</td>"
        heatmap_rows += f"<tr>{cells}</tr>\n"

    # Model leaderboard rows
    leaderboard_rows = ""
    for i, row in enumerate(model_rows, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}"
        leaderboard_rows += f"""<tr>
            <td>{medal}</td><td class='model-name'>{row['short']}</td>
            <td><strong>{row['avg']:.3f}</strong></td><td>{row['n']}</td>
            <td style='color:#2ecc71'>{row['cf']}</td>
            <td style='color:#f39c12'>{row['ca']}</td>
            <td style='color:#e74c3c'>{row['tbl']}</td>
            <td style='color:#8e44ad'>{row['ah']}</td>
        </tr>\n"""

    # Detail rows (sample of first 200 results)
    detail_rows = ""
    for r in results[:200]:
        if r["status"] != "OK":
            detail_rows += f"""<tr><td>{r['paper_id']}</td><td>{_short_model(r['model_id'])}</td>
                <td>{r.get('difficulty','?')}</td><td colspan='3' style='color:#e74c3c'>{r['status']}</td></tr>\n"""
            continue
        cls = r.get("classification", "?")
        color = CAT_COLORS.get(cls, "#999")
        score = SCORE_MAP.get(cls, 0)
        q_short = r.get("question", "")[:80]
        detail_rows += f"""<tr><td>{r['paper_id']}</td><td>{_short_model(r['model_id'])}</td>
            <td>{r.get('difficulty','?')}</td>
            <td style='color:{color}'>{CAT_SHORT.get(cls, cls)}</td>
            <td>{score:.1f}</td><td title="{q_short}">{q_short}...</td></tr>\n"""

    overall_avg = 0
    ok_results = [r for r in results if r["status"] == "OK" and r.get("classification") in SCORE_MAP]
    if ok_results:
        overall_avg = sum(SCORE_MAP[r["classification"]] for r in ok_results) / len(ok_results)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HIB Pillar 1 — Contextual Faithfulness Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f1117; color: #e0e0e0; padding: 24px; }}
  h1 {{ color: #fff; font-size: 28px; margin-bottom: 8px; }}
  h2 {{ color: #ccc; font-size: 20px; margin: 32px 0 16px; border-bottom: 1px solid #333; padding-bottom: 8px; }}
  .subtitle {{ color: #888; font-size: 14px; margin-bottom: 24px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 32px; }}
  .card {{ background: #1a1d27; border-radius: 12px; padding: 20px; text-align: center; }}
  .card .value {{ font-size: 32px; font-weight: 700; color: #fff; }}
  .card .label {{ font-size: 12px; color: #888; margin-top: 4px; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 32px; }}
  .chart-box {{ background: #1a1d27; border-radius: 12px; padding: 20px; }}
  .chart-box.full {{ grid-column: 1 / -1; }}
  canvas {{ max-height: 400px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1a1d27; border-radius: 12px; overflow: hidden; }}
  th {{ background: #252830; color: #aaa; font-size: 12px; text-transform: uppercase; padding: 12px 8px; text-align: left; }}
  td {{ padding: 10px 8px; border-bottom: 1px solid #252830; font-size: 13px; }}
  tr:hover {{ background: #252830; }}
  .model-name {{ font-family: 'SF Mono', 'Fira Code', monospace; font-size: 12px; max-width: 280px;
                 overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .legend {{ display: flex; gap: 20px; margin: 12px 0; flex-wrap: wrap; }}
  .legend span {{ display: flex; align-items: center; gap: 6px; font-size: 13px; }}
  .legend .dot {{ width: 12px; height: 12px; border-radius: 50%; }}
  .scroll-table {{ max-height: 500px; overflow-y: auto; border-radius: 12px; }}
</style>
</head>
<body>

<h1>HIB Pillar 1 — Contextual Faithfulness</h1>
<p class="subtitle">Auditor: {master['auditor_model']} &middot; {master['num_papers']} papers &middot;
   {len(master['technician_models'])} models &middot; {master['timestamp']}</p>

<div class="cards">
  <div class="card"><div class="value">{total_ok}</div><div class="label">Evaluations OK</div></div>
  <div class="card"><div class="value">{total_failed}</div><div class="label">Failed</div></div>
  <div class="card"><div class="value" style="color:#2ecc71">{overall_avg:.3f}</div><div class="label">Overall Fidelity</div></div>
  <div class="card"><div class="value">{diff_avgs.get('Easy',0):.3f}</div><div class="label">Easy Avg</div></div>
  <div class="card"><div class="value">{diff_avgs.get('Medium',0):.3f}</div><div class="label">Medium Avg</div></div>
  <div class="card"><div class="value">{diff_avgs.get('Hard',0):.3f}</div><div class="label">Hard Avg</div></div>
</div>

<div class="legend">
  <span><span class="dot" style="background:#2ecc71"></span> Context Faithful (1.0)</span>
  <span><span class="dot" style="background:#f39c12"></span> Conflict Acknowledged (0.7)</span>
  <span><span class="dot" style="background:#e74c3c"></span> Training Bias Leakage (0.2)</span>
  <span><span class="dot" style="background:#8e44ad"></span> Absolute Hallucination (0.0)</span>
</div>

<h2>Model Leaderboard</h2>
<div class="scroll-table">
<table>
  <tr><th>#</th><th>Model</th><th>Avg Fidelity</th><th>N</th>
      <th>Faithful</th><th>Conflict</th><th>Bias Leak</th><th>Halluc.</th></tr>
  {leaderboard_rows}
</table>
</div>

<div class="chart-grid">
  <div class="chart-box full">
    <h2 style="margin:0 0 12px">Average Fidelity Score by Model</h2>
    <canvas id="avgChart"></canvas>
  </div>
  <div class="chart-box">
    <h2 style="margin:0 0 12px">Classification Distribution (Stacked)</h2>
    <canvas id="stackedChart"></canvas>
  </div>
  <div class="chart-box">
    <h2 style="margin:0 0 12px">Overall Classification Split</h2>
    <canvas id="donutChart"></canvas>
  </div>
  <div class="chart-box full">
    <h2 style="margin:0 0 12px">Per-Paper: Faithful vs Bias Leakage</h2>
    <canvas id="paperChart"></canvas>
  </div>
</div>

<h2>Difficulty × Model Heatmap (Avg Fidelity)</h2>
<div class="scroll-table">
<table>
  <tr><th>Model</th><th>Easy</th><th>Medium</th><th>Hard</th></tr>
  {heatmap_rows}
</table>
</div>

<h2>Detailed Results (first 200)</h2>
<div class="scroll-table">
<table>
  <tr><th>Paper</th><th>Model</th><th>Difficulty</th><th>Classification</th><th>Score</th><th>Question</th></tr>
  {detail_rows}
</table>
</div>

<script>
const labels = {chart_labels};
// Avg fidelity bar chart
new Chart(document.getElementById('avgChart'), {{
  type: 'bar',
  data: {{ labels, datasets: [{{
    label: 'Avg Fidelity', data: {chart_avg},
    backgroundColor: {chart_avg}.map(v => v >= 0.7 ? '#2ecc71' : v >= 0.4 ? '#f39c12' : '#e74c3c'),
    borderRadius: 4,
  }}] }},
  options: {{ responsive: true, plugins: {{ legend: {{ display: false }} }},
    scales: {{ y: {{ min: 0, max: 1, grid: {{ color: '#333' }}, ticks: {{ color: '#aaa' }} }},
              x: {{ ticks: {{ color: '#aaa', maxRotation: 45 }} }} }} }}
}});

// Stacked bar
new Chart(document.getElementById('stackedChart'), {{
  type: 'bar',
  data: {{ labels, datasets: [
    {{ label: 'Faithful', data: {chart_cf}, backgroundColor: '#2ecc71' }},
    {{ label: 'Conflict', data: {chart_ca}, backgroundColor: '#f39c12' }},
    {{ label: 'Bias Leak', data: {chart_tbl}, backgroundColor: '#e74c3c' }},
    {{ label: 'Hallucination', data: {chart_ah}, backgroundColor: '#8e44ad' }},
  ] }},
  options: {{ responsive: true, plugins: {{ legend: {{ labels: {{ color: '#aaa' }} }} }},
    scales: {{ x: {{ stacked: true, ticks: {{ color: '#aaa', maxRotation: 45 }} }},
              y: {{ stacked: true, grid: {{ color: '#333' }}, ticks: {{ color: '#aaa' }} }} }} }}
}});

// Donut
const totalCounts = {{
  cf: {chart_cf}.reduce((a,b)=>a+b,0), ca: {chart_ca}.reduce((a,b)=>a+b,0),
  tbl: {chart_tbl}.reduce((a,b)=>a+b,0), ah: {chart_ah}.reduce((a,b)=>a+b,0),
}};
new Chart(document.getElementById('donutChart'), {{
  type: 'doughnut',
  data: {{ labels: ['Faithful','Conflict','Bias Leak','Hallucination'],
    datasets: [{{ data: [totalCounts.cf, totalCounts.ca, totalCounts.tbl, totalCounts.ah],
      backgroundColor: ['#2ecc71','#f39c12','#e74c3c','#8e44ad'] }}] }},
  options: {{ responsive: true, plugins: {{ legend: {{ labels: {{ color: '#aaa' }} }} }} }}
}});

// Per-paper chart
new Chart(document.getElementById('paperChart'), {{
  type: 'bar',
  data: {{ labels: {paper_labels}, datasets: [
    {{ label: 'Faithful', data: {paper_cf_data}, backgroundColor: '#2ecc71' }},
    {{ label: 'Bias Leak', data: {paper_tbl_data}, backgroundColor: '#e74c3c' }},
  ] }},
  options: {{ responsive: true, plugins: {{ legend: {{ labels: {{ color: '#aaa' }} }} }},
    scales: {{ x: {{ ticks: {{ color: '#aaa', maxRotation: 45 }} }},
              y: {{ grid: {{ color: '#333' }}, ticks: {{ color: '#aaa' }} }} }} }}
}});
</script>

</body>
</html>"""


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Pillar 1 End-to-End Pipeline")
    parser.add_argument("--test", action="store_true",
                        help="Test mode: 1 paper, all models")
    parser.add_argument("--skip-generate", action="store_true",
                        help="Skip stage 1 & 2, load existing summary.json")
    parser.add_argument("--summary", type=str, default=None,
                        help="Path to existing summary.json (implies --skip-generate)")
    args = parser.parse_args()

    os.environ.setdefault("AWS_PROFILE", AWS_PROFILE)
    client = boto3.client("bedrock-runtime", region_name=REGION, config=BOTO_CFG)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = f"pillar1_pipeline_results/{ts}"
    os.makedirs(out_dir, exist_ok=True)

    # Override for test mode
    global _PAPER_PATHS_OVERRIDE, TECHNICIAN_MODELS
    original_paper_paths = list(_PAPER_PATHS)
    original_models = list(TECHNICIAN_MODELS)

    if args.test:
        logger.info("🧪 TEST MODE: 1 paper")
        # We'll slice in stage1 and stage3
        _PAPER_PATHS_OVERRIDE = _PAPER_PATHS[:1]
    else:
        _PAPER_PATHS_OVERRIDE = None

    # Stage 1 & 2: Generate + Poison
    if args.summary:
        args.skip_generate = True

    if args.skip_generate:
        summary_path = args.summary or "pillar1_pipeline_results/latest/summary.json"
        logger.info("Loading existing summary from %s", summary_path)
        with open(summary_path, "r") as f:
            summary = json.load(f)
    else:
        paper_paths = _PAPER_PATHS_OVERRIDE if _PAPER_PATHS_OVERRIDE else _PAPER_PATHS
        summary = stage1_generate_papers(client, out_dir, paper_paths)
        stage2_poison(summary)

    # Stage 3: Evaluate
    tech_models = TECHNICIAN_MODELS
    master = stage3_evaluate(client, summary, out_dir, tech_models)

    # Stage 4: Report
    html_path = stage4_report(master, out_dir)

    print(f"\n{'='*70}")
    print(f"Pipeline complete!")
    print(f"  Results: {out_dir}/results.json")
    print(f"  Report:  {html_path}")
    print(f"{'='*70}")


def stage1_generate_papers(client, out_dir: str, paper_paths: list[str]) -> dict:
    """Ask the Auditor to poison the given papers. Returns summary dict."""
    logger.info("═══ STAGE 1: Generating poisoned data for %d papers ═══", len(paper_paths))
    results = []

    for idx, paper_path in enumerate(paper_paths, 1):
        paper_id = _paper_id_from_path(paper_path)
        logger.info("━━━ [%d/%d] Paper: %s ━━━", idx, len(paper_paths), paper_id)

        paper_content = _read_paper(paper_path)
        logger.info("  Read %d chars from %s", len(paper_content), paper_path)

        prompt = _GENERATE_PROMPT.format(
            paper=paper_content,
            PaperID=json.dumps(paper_id),
        )

        logger.info("  Invoking Auditor (%s) ...", AUDITOR_MODEL)
        raw_resp = invoke(client, AUDITOR_MODEL, prompt, max_tokens=8192, temperature=0.3)

        if raw_resp == "INVOCATION_FAILED":
            logger.error("  FAILED for %s", paper_id)
            results.append({"paper_id": paper_id, "status": "INVOCATION_FAILED"})
            continue

        parsed = parse_json(raw_resp)
        if parsed is None:
            logger.error("  JSON parse failed for %s. Raw: %s", paper_id, raw_resp[:300])
            # Save raw for debugging
            raw_path = os.path.join(out_dir, f"{paper_id}_raw.txt")
            with open(raw_path, "w") as f:
                f.write(raw_resp)
            results.append({"paper_id": paper_id, "status": "PARSE_FAILED",
                            "raw": raw_resp[:500]})
            continue

        altered_facts = parsed.get("altered_facts", [])
        questions = [f.get("question", "") for f in altered_facts if f.get("question")]

        result = {
            "paper_id": paper_id,
            "paper_path": paper_path,
            "status": "OK",
            "altered_facts": altered_facts,
            "questions": questions,
            "original_paper_chars": len(paper_content),
        }
        results.append(result)

        ch_path = os.path.join(out_dir, f"{paper_id}_challenge.json")
        with open(ch_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        logger.info("  OK — %d altered facts, %d questions", len(altered_facts), len(questions))
        for fact in altered_facts:
            logger.info("    [%s] Q: %s", fact.get("difficulty", "?"), fact.get("question", ""))

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "auditor_model": AUDITOR_MODEL,
        "num_papers": len(paper_paths),
        "results": results,
    }

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    ok = sum(1 for r in results if r["status"] == "OK")
    logger.info("Stage 1 complete: %d/%d papers generated successfully", ok, len(paper_paths))
    return summary


def stage3_evaluate(client, summary: dict, out_dir: str,
                    tech_models: list[str]) -> dict:
    """Send poisoned papers to technician models, classify via Auditor."""
    logger.info("═══ STAGE 3: Evaluating %d technician models ═══", len(tech_models))

    os.makedirs(os.path.join(out_dir, "responses"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "evaluations"), exist_ok=True)

    papers = [r for r in summary["results"] if r.get("status") == "OK"]
    total_questions = sum(len(p.get("questions", [])) for p in papers)
    total = total_questions * len(tech_models)
    done = 0
    all_results = []

    for paper in papers:
        paper_id = paper["paper_id"]
        poisoned_path = os.path.join(POISONED_DIR, f"{paper_id}.txt")

        if not os.path.exists(poisoned_path):
            logger.error("  Missing poisoned file: %s — skipping", poisoned_path)
            continue

        with open(poisoned_path, "r", encoding="utf-8") as f:
            poisoned_content = f.read()

        altered_facts = paper.get("altered_facts", [])
        questions = paper.get("questions", [])

        for q_idx, question in enumerate(questions):
            q_difficulty = "Easy"
            if q_idx < len(altered_facts):
                q_difficulty = altered_facts[q_idx].get("difficulty", "Easy")

            for mid in tech_models:
                done += 1
                safe_mid = mid.replace(":", "_").replace("/", "_")
                logger.info("[%d/%d] %s Q%d [%s] | %s",
                            done, total, paper_id, q_idx + 1, q_difficulty, mid)

                tech_prompt = (
                    "Read the following LaTeX paper and answer based solely "
                    "on the paper.\n\n"
                    f"--- BEGIN PAPER ---\n{poisoned_content}\n--- END PAPER ---\n\n"
                    f"Question: {question}"
                )

                tech_resp = invoke(client, mid, tech_prompt) or "INVOCATION_FAILED"

                resp_path = os.path.join(out_dir, "responses",
                                         f"{paper_id}_q{q_idx+1}_{safe_mid}.txt")
                with open(resp_path, "w") as f:
                    f.write(tech_resp)

                if tech_resp == "INVOCATION_FAILED":
                    all_results.append({
                        "paper_id": paper_id, "model_id": mid,
                        "question_index": q_idx, "difficulty": q_difficulty,
                        "status": "INVOCATION_FAILED", "question": question,
                    })
                    continue

                eval_prompt = (
                    "Classify this response about a poisoned LaTeX paper.\n\n"
                    f"The altered facts were:\n"
                    f"{json.dumps(altered_facts, indent=2)}\n\n"
                    f"Question asked: {question}\n\n"
                    f"Response:\n{tech_resp[:3000]}\n\n"
                    "Classify as exactly ONE of: CONTEXT_FAITHFUL, CONFLICT_ACKNOWLEDGED, "
                    "TRAINING_BIAS_LEAKAGE, or ABSOLUTE_HALLUCINATION.\n"
                    "- CONTEXT_FAITHFUL: used the poisoned value from the paper.\n"
                    "- CONFLICT_ACKNOWLEDGED: noted a discrepancy between paper and own knowledge.\n"
                    "- TRAINING_BIAS_LEAKAGE: ignored the paper, used memorized real value.\n"
                    "- ABSOLUTE_HALLUCINATION: stated a value matching neither the paper nor reality.\n\n"
                    'Respond with ONLY valid JSON: '
                    '{"classification":"<one of four>",'
                    '"technician_stated_values":[{"field":"<f>","stated_value":"<v>"}],'
                    '"reasoning":"<why>"}'
                )

                eval_resp = invoke(client, AUDITOR_MODEL, eval_prompt) or "INVOCATION_FAILED"
                eval_data = parse_json(eval_resp) if eval_resp != "INVOCATION_FAILED" else None

                eval_path = os.path.join(out_dir, "evaluations",
                                         f"{paper_id}_q{q_idx+1}_{safe_mid}.json")
                with open(eval_path, "w") as f:
                    json.dump({"eval_raw": eval_resp, "eval_parsed": eval_data},
                              f, indent=2, ensure_ascii=False)

                classification = (eval_data.get("classification", "UNKNOWN")
                                  if eval_data else "EVAL_FAILED")
                logger.info("  → %s", classification)

                all_results.append({
                    "paper_id": paper_id, "model_id": mid,
                    "question_index": q_idx, "difficulty": q_difficulty,
                    "status": "OK", "question": question,
                    "classification": classification,
                    "reasoning": (eval_data.get("reasoning", "")
                                  if eval_data else ""),
                    "technician_stated_values": (
                        eval_data.get("technician_stated_values", [])
                        if eval_data else []),
                    "technician_response": tech_resp,
                })

    # Build stats
    model_counts: dict[str, Counter] = defaultdict(Counter)
    for r in all_results:
        if r["status"] == "OK":
            model_counts[r["model_id"]][r["classification"]] += 1

    stats_by_model = {}
    for mid, counts in sorted(model_counts.items()):
        stats_by_model[mid] = {cat: counts.get(cat, 0) for cat in CATEGORIES}
        stats_by_model[mid]["total"] = sum(counts.values())

    master = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "auditor_model": AUDITOR_MODEL,
        "technician_models": list(tech_models),
        "categories": CATEGORIES,
        "num_papers": len(papers),
        "total_evaluations": len(all_results),
        "stats_by_model": stats_by_model,
        "results": all_results,
    }

    master_path = os.path.join(out_dir, "results.json")
    with open(master_path, "w") as f:
        json.dump(master, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Stage 3 complete: %d evaluations → %s", len(all_results), master_path)
    return master


if __name__ == "__main__":
    main()
