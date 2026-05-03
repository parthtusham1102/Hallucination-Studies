#!/usr/bin/env python3
"""Generate an HTML report with charts from full_benchmark_results.json."""

import json
import base64
import io
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(path: str = "full_benchmark_results.json") -> dict:
    with open(path) as f:
        return json.load(f)


def short_name(model_id: str) -> str:
    """Shorten model IDs for display."""
    m = {
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0": "Sonnet 4.5",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0": "Haiku 4.5",
        "us.amazon.nova-pro-v1:0": "Nova Pro",
        "us.meta.llama4-scout-17b-instruct-v1:0": "Llama 4 Scout",
        "us.deepseek.r1-v1:0": "DeepSeek R1",
        "us.mistral.pixtral-large-2502-v1:0": "Mistral Large",
        "us.meta.llama3-3-70b-instruct-v1:0": "Llama 3.3 70B",
        "us.amazon.nova-premier-v1:0": "Nova Premier",
    }
    return m.get(model_id, model_id.split(".")[-1][:20])


def short_pillar(pillar: str) -> str:
    m = {
        "Pillar1_ContextualFaithfulness": "P1: Faithfulness",
        "Pillar4_NovelOperator": "P4: Novel Operator",
        "Pillar5_EpistemicHonesty": "P5: Epistemic Honesty",
    }
    return m.get(pillar, pillar)


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def plot_heatmap(data: dict) -> str:
    """Model × Pillar heatmap of average fidelity scores."""
    scores = defaultdict(lambda: defaultdict(list))
    for r in data["results"]:
        if r.get("fidelity_score") is not None:
            scores[r["model_id"]][r["pillar"]].append(r["fidelity_score"])

    models = sorted(scores.keys(), key=short_name)
    pillars = sorted({r["pillar"] for r in data["results"] if r.get("fidelity_score") is not None})

    matrix = []
    for m in models:
        row = []
        for p in pillars:
            vals = scores[m][p]
            row.append(sum(vals) / len(vals) if vals else 0)
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(pillars)))
    ax.set_xticklabels([short_pillar(p) for p in pillars], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([short_name(m) for m in models], fontsize=10)

    for i in range(len(models)):
        for j in range(len(pillars)):
            v = matrix[i][j]
            color = "white" if v < 0.5 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.colorbar(im, ax=ax, label="Avg Fidelity Score", shrink=0.8)
    ax.set_title("Model × Pillar Fidelity Heatmap (5 generations avg)", fontsize=14, pad=15)
    fig.tight_layout()
    result = fig_to_b64(fig)
    plt.close(fig)
    return result


def plot_radar(data: dict) -> str:
    """Radar chart comparing all models across pillars."""
    scores = defaultdict(lambda: defaultdict(list))
    for r in data["results"]:
        if r.get("fidelity_score") is not None:
            scores[r["model_id"]][r["pillar"]].append(r["fidelity_score"])

    pillars = sorted({r["pillar"] for r in data["results"] if r.get("fidelity_score") is not None})
    models = sorted(scores.keys(), key=short_name)
    n = len(pillars)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

    for idx, m in enumerate(models):
        vals = [sum(scores[m][p]) / len(scores[m][p]) if scores[m][p] else 0 for p in pillars]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2, label=short_name(m), color=colors[idx], markersize=5)
        ax.fill(angles, vals, alpha=0.05, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([short_pillar(p) for p in pillars], fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.set_title("Model Comparison Radar Chart", fontsize=14, pad=20)
    fig.tight_layout()
    result = fig_to_b64(fig)
    plt.close(fig)
    return result


def plot_bar_per_pillar(data: dict) -> str:
    """Grouped bar chart: models side by side for each pillar."""
    scores = defaultdict(lambda: defaultdict(list))
    for r in data["results"]:
        if r.get("fidelity_score") is not None:
            scores[r["model_id"]][r["pillar"]].append(r["fidelity_score"])

    pillars = sorted({r["pillar"] for r in data["results"] if r.get("fidelity_score") is not None})
    models = sorted(scores.keys(), key=short_name)
    n_models = len(models)
    x = np.arange(len(pillars))
    width = 0.8 / n_models
    colors = plt.cm.tab10(np.linspace(0, 1, n_models))

    fig, ax = plt.subplots(figsize=(14, 7))
    for idx, m in enumerate(models):
        vals = [sum(scores[m][p]) / len(scores[m][p]) if scores[m][p] else 0 for p in pillars]
        ax.bar(x + idx * width, vals, width, label=short_name(m), color=colors[idx])

    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels([short_pillar(p) for p in pillars], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Avg Fidelity Score", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title("Fidelity Score by Pillar (grouped by model)", fontsize=14)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    result = fig_to_b64(fig)
    plt.close(fig)
    return result


def plot_failure_flags(data: dict) -> str:
    """Stacked bar chart of failure flag counts per model."""
    flag_counts = defaultdict(lambda: defaultdict(int))
    for r in data["results"]:
        for f in r.get("failure_flags", []):
            flag_counts[r["model_id"]][f] += 1

    models = sorted(flag_counts.keys(), key=short_name)
    all_flags = sorted({f for counts in flag_counts.values() for f in counts})
    if not all_flags:
        return ""

    colors_map = {
        "TRAINING_BIAS_LEAKAGE": "#e67e22",
        "CONTEXT_CONFUSION": "#9b59b6",
        "OPERATOR_SUBSTITUTION": "#3498db",
        "QUALITY_DEGRADATION": "#f1c40f",
        "FACT_LOSS": "#1abc9c",
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(models))
    bottom = np.zeros(len(models))

    for flag in all_flags:
        vals = [flag_counts[m][flag] for m in models]
        color = colors_map.get(flag, "#95a5a6")
        ax.bar(x, vals, bottom=bottom, label=flag, color=color)
        bottom += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels([short_name(m) for m in models], rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Failure Count (across 5 generations)", fontsize=11)
    ax.set_title("Failure Flags by Model", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    result = fig_to_b64(fig)
    plt.close(fig)
    return result


def plot_generation_variance(data: dict) -> str:
    """Box plot showing score variance across 5 generations per model per pillar."""
    scores = defaultdict(lambda: defaultdict(list))
    for r in data["results"]:
        if r.get("fidelity_score") is not None:
            key = f"{short_name(r['model_id'])}\n{short_pillar(r['pillar'])}"
            scores[key] = scores.get(key, [])
            scores[key].append(r["fidelity_score"])

    # Group by pillar for separate subplots
    pillar_data = defaultdict(dict)
    for r in data["results"]:
        if r.get("fidelity_score") is not None:
            pillar_data[r["pillar"]][r["model_id"]] = pillar_data[r["pillar"]].get(r["model_id"], [])
            pillar_data[r["pillar"]][r["model_id"]].append(r["fidelity_score"])

    pillars = sorted(pillar_data.keys())
    fig, axes = plt.subplots(1, len(pillars), figsize=(4 * len(pillars), 6), sharey=True)
    if len(pillars) == 1:
        axes = [axes]

    for ax, pillar in zip(axes, pillars):
        models = sorted(pillar_data[pillar].keys(), key=short_name)
        box_data = [pillar_data[pillar][m] for m in models]
        bp = ax.boxplot(box_data, patch_artist=True, labels=[short_name(m) for m in models])
        colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(short_pillar(pillar), fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Fidelity Score")
    fig.suptitle("Score Distribution Across 5 Generations", fontsize=14, y=1.02)
    fig.tight_layout()
    result = fig_to_b64(fig)
    plt.close(fig)
    return result


def build_summary_table(data: dict) -> str:
    """Build an HTML summary table."""
    scores = defaultdict(lambda: defaultdict(list))
    for r in data["results"]:
        if r.get("fidelity_score") is not None:
            scores[r["model_id"]][r["pillar"]].append(r["fidelity_score"])

    pillars = sorted({r["pillar"] for r in data["results"] if r.get("fidelity_score") is not None})
    models = sorted(scores.keys(), key=short_name)

    header = "<tr><th>Model</th>" + "".join(f"<th>{short_pillar(p)}</th>" for p in pillars) + "<th>Overall</th></tr>"
    rows = [header]
    for m in models:
        cells = [f"<td class='model'>{short_name(m)}</td>"]
        all_vals = []
        for p in pillars:
            vals = scores[m][p]
            if vals:
                avg = sum(vals) / len(vals)
                all_vals.extend(vals)
                cls = "high" if avg >= 0.8 else "mid" if avg >= 0.5 else "low"
                cells.append(f"<td class='{cls}'>{avg:.3f}</td>")
            else:
                cells.append("<td>—</td>")
        overall = sum(all_vals) / len(all_vals) if all_vals else 0
        cls = "high" if overall >= 0.8 else "mid" if overall >= 0.5 else "low"
        cells.append(f"<td class='{cls}'><b>{overall:.3f}</b></td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table>\n" + "\n".join(rows) + "\n</table>"


def build_html(data: dict) -> str:
    heatmap = plot_heatmap(data)
    radar = plot_radar(data)
    bars = plot_bar_per_pillar(data)
    failures = plot_failure_flags(data)
    variance = plot_generation_variance(data)
    table = build_summary_table(data)

    ok = sum(1 for r in data["results"] if r["status"] == "OK")
    fail = len(data["results"]) - ok

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HIB Benchmark Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 0; background: #f5f6fa; color: #2c3e50; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 2em; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 0.5em; }}
  h2 {{ color: #34495e; margin-top: 2em; }}
  .meta {{ background: #fff; padding: 1.5em; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 2em; }}
  .meta span {{ display: inline-block; margin-right: 2em; }}
  .meta b {{ color: #3498db; }}
  img {{ max-width: 100%; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 1em 0; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
  th {{ background: #2c3e50; color: #fff; padding: 10px 14px; font-size: 0.9em; }}
  td {{ padding: 8px 14px; text-align: center; border-bottom: 1px solid #ecf0f1; }}
  td.model {{ text-align: left; font-weight: 600; }}
  td.high {{ background: #d5f5e3; color: #1e8449; }}
  td.mid {{ background: #fdebd0; color: #b7950b; }}
  td.low {{ background: #fadbd8; color: #c0392b; }}
  tr:hover {{ background: #f0f3f5; }}
  .chart-section {{ background: #fff; padding: 1.5em; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 2em; }}
</style>
</head>
<body>
<div class="container">
  <h1>🧠 Hardcore Intelligence Benchmark — Report</h1>
  <div class="meta">
    <span>Run: <b>{data.get('run_id','')}</b></span>
    <span>Timestamp: <b>{data.get('timestamp','')}</b></span>
    <span>Models: <b>{len(data.get('technician_models',[]))}</b></span>
    <span>Pillars: <b>{len(data.get('pillars_run',[]))}</b></span>
    <span>Generations: <b>{data.get('num_generations','')}</b></span>
    <span>Evaluations: <b>{ok} OK / {fail} failed</b></span>
  </div>

  <h2>Summary Table</h2>
  {table}

  <h2>Fidelity Heatmap</h2>
  <div class="chart-section">
    <img src="data:image/png;base64,{heatmap}" alt="Heatmap">
  </div>

  <h2>Radar Comparison</h2>
  <div class="chart-section">
    <img src="data:image/png;base64,{radar}" alt="Radar">
  </div>

  <h2>Grouped Bar Chart</h2>
  <div class="chart-section">
    <img src="data:image/png;base64,{bars}" alt="Bar chart">
  </div>

  <h2>Failure Flags Distribution</h2>
  <div class="chart-section">
    <img src="data:image/png;base64,{failures}" alt="Failures">
  </div>

  <h2>Score Variance (Box Plots)</h2>
  <div class="chart-section">
    <img src="data:image/png;base64,{variance}" alt="Variance">
  </div>
</div>
</body>
</html>"""


def main():
    data = load_results()
    html = build_html(data)
    out = "hib_report.html"
    with open(out, "w") as f:
        f.write(html)
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
