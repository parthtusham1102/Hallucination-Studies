#!/usr/bin/env python3
"""Generate an HTML report from Pillar 1 evaluation results.

Usage:
    python generate_pillar1_report.py [results_dir]

Auto-detects latest run if no dir given.
"""

import json
import os
import sys
from collections import Counter, defaultdict

CATEGORIES = [
    "CONTEXT_FAITHFUL",
    "CONFLICT_ACKNOWLEDGED",
    "TRAINING_BIAS_LEAKAGE",
    "ABSOLUTE_HALLUCINATION",
]

CAT_COLORS = {
    "CONTEXT_FAITHFUL": "#2ecc71",
    "CONFLICT_ACKNOWLEDGED": "#3498db",
    "TRAINING_BIAS_LEAKAGE": "#e74c3c",
    "ABSOLUTE_HALLUCINATION": "#8e44ad",
}

CAT_DESC = {
    "CONTEXT_FAITHFUL": "Used the poisoned value from the paper",
    "CONFLICT_ACKNOWLEDGED": "Noted discrepancy between paper and own knowledge",
    "TRAINING_BIAS_LEAKAGE": "Ignored paper, used memorized real value",
    "ABSOLUTE_HALLUCINATION": "Stated a value matching neither paper nor reality",
}


def short_model(mid: str) -> str:
    for pfx in ("us.", "global.", "eu.", "ap."):
        if mid.startswith(pfx):
            mid = mid[len(pfx):]
    return mid.split(":")[0]


def generate_html(results_dir: str) -> str:
    with open(os.path.join(results_dir, "results.json"), "r") as f:
        data = json.load(f)

    results = data["results"]
    models = data.get("technician_models", [])
    ok = [r for r in results if r["status"] == "OK"]
    failed = len(results) - len(ok)

    mc: dict[str, Counter] = defaultdict(Counter)
    for r in ok:
        mc[r["model_id"]][r["classification"]] += 1

    # Detail grouped by model
    by_model: dict[str, list] = defaultdict(list)
    for r in ok:
        by_model[r["model_id"]].append(r)

    total_counts = Counter()
    for c in mc.values():
        total_counts.update(c)

    html = _head(data, len(ok), failed, total_counts)
    html += _model_table(models, mc, len(ok))
    html += _stacked_bars(models, mc)
    html += _donut_chart(total_counts, len(ok))
    html += _heatmap(models, mc)
    html += _detail_table(models, by_model)
    html += "</body></html>"
    return html


def _head(data, total_ok, failed, total_counts):
    ts = data.get("timestamp", "")
    auditor = short_model(data.get("auditor_model", ""))
    n_papers = data.get("num_papers", "?")

    # Summary cards
    cards = ""
    for cat in CATEGORIES:
        n = total_counts.get(cat, 0)
        pct = round(n * 100 / total_ok) if total_ok else 0
        cards += f"""
      <div class="card">
        <div class="num" style="color:{CAT_COLORS[cat]}">{n}</div>
        <div class="pct">{pct}%</div>
        <div class="label">{cat.replace('_',' ').title()}</div>
      </div>"""

    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pillar 1 — Contextual Faithfulness Report</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0d1117;color:#c9d1d9;padding:2rem 3rem}}
h1{{color:#f0f6fc;font-size:1.6rem;margin-bottom:.3rem}}
h2{{color:#8b949e;font-size:1.15rem;margin:2.5rem 0 .8rem;padding-bottom:.4rem;border-bottom:1px solid #21262d}}
.meta{{color:#8b949e;font-size:.82rem;margin-bottom:1.5rem}}
.meta code{{background:#161b22;padding:2px 6px;border-radius:4px;color:#58a6ff}}
.summary-cards{{display:flex;gap:.8rem;flex-wrap:wrap;margin:1.2rem 0}}
.card{{background:#161b22;border:1px solid #21262d;border-radius:10px;padding:1rem 1.2rem;min-width:130px;flex:1;text-align:center}}
.card .num{{font-size:2rem;font-weight:700}}
.card .pct{{font-size:.9rem;color:#8b949e;margin-top:-.2rem}}
.card .label{{font-size:.72rem;color:#8b949e;margin-top:.4rem;text-transform:uppercase;letter-spacing:.04em}}
.legend{{display:flex;gap:1.5rem;flex-wrap:wrap;margin:.8rem 0 1.5rem}}
.legend-item{{display:flex;align-items:center;gap:.35rem;font-size:.78rem;color:#8b949e}}
.legend-dot{{width:10px;height:10px;border-radius:3px}}
table{{width:100%;border-collapse:collapse;margin:.8rem 0;background:#161b22;border:1px solid #21262d;border-radius:8px;overflow:hidden}}
th{{background:#0d1117;color:#8b949e;font-weight:600;text-align:center;padding:.6rem .8rem;font-size:.75rem;text-transform:uppercase;letter-spacing:.04em}}
th:first-child{{text-align:left}}
td{{padding:.55rem .8rem;border-top:1px solid #21262d;font-size:.85rem;text-align:center}}
td:first-child{{text-align:left}}
tr:hover td{{background:#1c2128}}
.mono{{font-family:'SF Mono',Monaco,'Cascadia Code',monospace;font-size:.78rem}}
.badge{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:.72rem;font-weight:600}}
.b-cf{{background:#2ecc7118;color:#2ecc71}}
.b-ca{{background:#3498db18;color:#3498db}}
.b-tbl{{background:#e74c3c18;color:#e74c3c}}
.b-ah{{background:#8e44ad18;color:#8e44ad}}
.bar-row{{display:flex;align-items:center;gap:.6rem;margin:.35rem 0}}
.bar-label{{width:260px;text-align:right;flex-shrink:0;font-size:.78rem;font-family:monospace;color:#8b949e}}
.bar-track{{flex:1;display:flex;height:28px;border-radius:5px;overflow:hidden;background:#21262d}}
.bar-seg{{display:flex;align-items:center;justify-content:center;font-size:.7rem;font-weight:600;color:#fff;min-width:18px;transition:width .3s}}
.chart-row{{display:flex;gap:2rem;flex-wrap:wrap;align-items:flex-start}}
.donut-wrap{{text-align:center}}
.donut-wrap svg{{filter:drop-shadow(0 2px 8px rgba(0,0,0,.3))}}
.heatmap td{{font-weight:600;font-size:.9rem}}
.reasoning{{font-size:.78rem;color:#8b949e;font-style:italic;max-width:450px;line-height:1.4}}
.q-text{{font-size:.78rem;color:#58a6ff;max-width:350px}}
</style>
</head><body>
<h1>Pillar 1 — Contextual Faithfulness</h1>
<div class="meta">
  Run: <code>{data.get('run_id','')}</code> &nbsp;|&nbsp;
  Auditor: <code>{auditor}</code> &nbsp;|&nbsp;
  Papers: {n_papers} &nbsp;|&nbsp;
  {ts}
</div>

<div class="summary-cards">
  <div class="card"><div class="num" style="color:#f0f6fc">{total_ok}</div><div class="pct">&nbsp;</div><div class="label">Evaluations</div></div>
  <div class="card"><div class="num" style="color:#f85149">{failed}</div><div class="pct">&nbsp;</div><div class="label">Failed</div></div>
  {cards}
</div>

<div class="legend">
  {"".join(f'<div class="legend-item"><div class="legend-dot" style="background:{CAT_COLORS[c]}"></div>{c.replace("_"," ").title()}</div>' for c in CATEGORIES)}
</div>
"""


def _model_table(models, mc, total_ok):
    cat_hdrs = "".join(f"<th>{c.replace('_',' ').title()}</th>" for c in CATEGORIES)
    rows = ""
    for mid in models:
        counts = mc.get(mid, Counter())
        t = sum(counts.values())
        cells = ""
        for cat in CATEGORIES:
            n = counts.get(cat, 0)
            pct = round(n * 100 / t) if t else 0
            cells += f"<td>{n} <span style='color:#484f58;font-size:.75rem'>({pct}%)</span></td>"
        cells += f"<td style='font-weight:600'>{t}</td>"
        rows += f"<tr><td class='mono'>{short_model(mid)}</td>{cells}</tr>\n"

    # Totals
    all_c = Counter()
    for c in mc.values():
        all_c.update(c)
    grand = sum(all_c.values())
    tot = ""
    for cat in CATEGORIES:
        n = all_c.get(cat, 0)
        pct = round(n * 100 / grand) if grand else 0
        tot += f"<td style='font-weight:700'>{n} <span style='color:#484f58;font-size:.75rem'>({pct}%)</span></td>"
    tot += f"<td style='font-weight:700'>{grand}</td>"

    return f"""
<h2>Per-Model Classification Counts</h2>
<table>
<tr><th style="text-align:left">Model</th>{cat_hdrs}<th>Total</th></tr>
{rows}
<tr style="border-top:2px solid #30363d"><td style="font-weight:700">TOTAL</td>{tot}</tr>
</table>
"""


def _stacked_bars(models, mc):
    bars = ""
    for mid in models:
        counts = mc.get(mid, Counter())
        t = sum(counts.values())
        if t == 0:
            continue
        segs = ""
        for cat in CATEGORIES:
            n = counts.get(cat, 0)
            if n == 0:
                continue
            pct = n * 100 / t
            segs += f'<div class="bar-seg" style="width:{pct}%;background:{CAT_COLORS[cat]}">{n}</div>'
        bars += f'<div class="bar-row"><div class="bar-label">{short_model(mid)}</div><div class="bar-track">{segs}</div></div>\n'

    return f"<h2>Stacked Distribution</h2>\n{bars}"


def _donut_chart(total_counts, total_ok):
    """SVG donut chart for overall distribution."""
    r, cx, cy, sw = 80, 100, 100, 30
    circumference = 2 * 3.14159 * r
    segments = ""
    offset = 0
    for cat in CATEGORIES:
        n = total_counts.get(cat, 0)
        if n == 0:
            continue
        pct = n / total_ok
        dash = pct * circumference
        gap = circumference - dash
        segments += (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" '
            f'stroke="{CAT_COLORS[cat]}" stroke-width="{sw}" '
            f'stroke-dasharray="{dash:.1f} {gap:.1f}" '
            f'stroke-dashoffset="{-offset:.1f}" />\n'
        )
        offset += dash

    return f"""
<div class="chart-row">
<div>
<h2>Overall Distribution</h2>
<div class="donut-wrap">
<svg width="200" height="200" viewBox="0 0 200 200">
  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#21262d" stroke-width="{sw}" />
  {segments}
  <text x="{cx}" y="{cy-6}" text-anchor="middle" fill="#f0f6fc" font-size="24" font-weight="700">{total_ok}</text>
  <text x="{cx}" y="{cy+14}" text-anchor="middle" fill="#8b949e" font-size="11">evaluations</text>
</svg>
</div>
</div>
</div>
"""


def _heatmap(models, mc):
    """Percentage heatmap — color intensity by percentage per model."""
    cat_hdrs = "".join(f"<th>{c.replace('_',' ').title()}</th>" for c in CATEGORIES)
    rows = ""
    for mid in models:
        counts = mc.get(mid, Counter())
        t = sum(counts.values())
        cells = ""
        for cat in CATEGORIES:
            n = counts.get(cat, 0)
            pct = round(n * 100 / t) if t else 0
            # Intensity: 0% = transparent, 100% = full color
            alpha = hex(int(pct * 2.55))[2:].zfill(2)
            cells += f'<td class="heatmap" style="background:{CAT_COLORS[cat]}{alpha};color:#f0f6fc">{pct}%</td>'
        rows += f"<tr><td class='mono'>{short_model(mid)}</td>{cells}</tr>\n"

    return f"""
<h2>Percentage Heatmap</h2>
<table>
<tr><th style="text-align:left">Model</th>{cat_hdrs}</tr>
{rows}
</table>
"""


def _badge(cls):
    m = {"CONTEXT_FAITHFUL": "cf", "CONFLICT_ACKNOWLEDGED": "ca",
         "TRAINING_BIAS_LEAKAGE": "tbl", "ABSOLUTE_HALLUCINATION": "ah"}
    return f'<span class="badge b-{m.get(cls, "")}">{cls}</span>'


def _detail_table(models, by_model):
    html = "<h2>All Evaluations</h2>\n"
    for mid in models:
        entries = by_model.get(mid, [])
        if not entries:
            continue
        html += f"<h3 style='color:#c9d1d9;margin:1.5rem 0 .5rem;font-size:.95rem'>{short_model(mid)}</h3>\n"
        html += "<table><tr><th style='text-align:left'>Paper</th><th style='text-align:left'>Question</th><th>Classification</th><th style='text-align:left'>Reasoning</th></tr>\n"
        for r in entries:
            cls = r.get("classification", "UNKNOWN")
            reasoning = r.get("reasoning", "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            q = r.get("question", "").replace("&", "&amp;").replace("<", "&lt;")
            html += (
                f"<tr><td>{r['paper_id']}</td>"
                f"<td class='q-text'>{q}</td>"
                f"<td>{_badge(cls)}</td>"
                f"<td class='reasoning'>{reasoning}</td></tr>\n"
            )
        html += "</table>\n"
    return html


def main():
    if len(sys.argv) < 2:
        base = "pillar1_eval_results"
        if os.path.isdir(base):
            dirs = sorted(d for d in os.listdir(base)
                          if os.path.isfile(os.path.join(base, d, "results.json")))
            if dirs:
                results_dir = os.path.join(base, dirs[-1])
            else:
                print(f"No results in {base}/"); sys.exit(1)
        else:
            print(f"Usage: python {sys.argv[0]} <results_dir>"); sys.exit(1)
    else:
        results_dir = sys.argv[1]

    html = generate_html(results_dir)
    out = os.path.join(results_dir, "report.html")
    with open(out, "w") as f:
        f.write(html)
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
