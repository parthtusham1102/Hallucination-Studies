#!/usr/bin/env python3
"""Generate the Pillar 2 HTML report and updated context.md from existing results on disk.

Reads all result JSONs from output/pillar2_full/results/, filters to the 16 current models,
excludes INVOCATION_FAILED entries, and produces the report.
"""
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

RUN_DIR = "output/pillar2_full"
DIFFICULTIES = ["Easy", "Medium", "Hard"]

DIFFICULTY_PARAMS = {
    "Easy":   {"entities": 10, "operations": 12},
    "Medium": {"entities": 15, "operations": 25},
    "Hard":   {"entities": 20, "operations": 35},
}

CURRENT_MODELS = {
    "Claude Sonnet 4.5", "Claude Haiku 4.5", "Llama 4 Scout 17B", "DeepSeek R1",
    "DeepSeek V3.2", "Llama 4 Maverick 17B",
    "Nova Premier", "Nova Pro v1", "Qwen3 Next 80B", "Qwen3 VL 235B",
    "GPT OSS 120B", "GPT OSS 20B", "Gemma 3 27B", "Kimi K2.5", "Llama 3.3 70B",
    "Claude Sonnet 4.5 Thinking", "Claude Haiku 4.5 Thinking",
}

def load_results():
    results = []
    results_dir = os.path.join(RUN_DIR, "results")
    for model_dir in Path(results_dir).iterdir():
        if not model_dir.is_dir():
            continue
        for fp in model_dir.glob("*.json"):
            with open(fp) as f:
                r = json.load(f)
            if r.get("model") in CURRENT_MODELS and r.get("status") == "OK":
                results.append(r)
    return results


def generate_report(results):
    # Aggregate by model x difficulty
    agg = {}
    mismatch_agg = {}
    for r in results:
        model = r["model"]
        diff = r["difficulty"]
        agg.setdefault(model, {}).setdefault(diff, []).append(r["fidelity_score"])
        mismatch_agg.setdefault(model, {}).setdefault(diff, []).append(r.get("mismatches", 0))

    # Overall averages for sorting
    model_avgs = {}
    for model in agg:
        all_scores = []
        for d in DIFFICULTIES:
            all_scores.extend(agg[model].get(d, []))
        model_avgs[model] = statistics.mean(all_scores) if all_scores else 0

    sorted_models = sorted(model_avgs, key=model_avgs.get, reverse=True)

    # Count samples per model
    model_counts = {}
    for model in agg:
        model_counts[model] = sum(len(agg[model].get(d, [])) for d in DIFFICULTIES)

    html = ["""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>HIB Pillar 2 — Entity Stability Full Report</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 40px; background: #f8f9fa; color: #1a1a2e; }
h1 { color: #1a1a2e; border-bottom: 3px solid #1a1a2e; padding-bottom: 10px; }
h2 { color: #16213e; margin-top: 40px; }
table { border-collapse: collapse; width: 100%; margin: 20px 0; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }
th, td { border: 1px solid #dee2e6; padding: 10px 14px; text-align: center; }
th { background: #1a1a2e; color: white; font-size: 13px; }
tr:nth-child(even) { background: #f8f9fa; }
tr:hover { background: #e9ecef; }
.score-high { color: #2d6a4f; font-weight: bold; }
.score-mid { color: #e67700; font-weight: bold; }
.score-low { color: #c92a2a; font-weight: bold; }
.meta { color: #666; font-size: 14px; line-height: 1.6; }
.rank { color: #666; font-size: 12px; }
.note { background: #fff3cd; border: 1px solid #ffc107; padding: 12px; border-radius: 4px; margin: 15px 0; font-size: 14px; }
</style></head><body>
<h1>HIB Pillar 2 — Entity Stability (The Identity Labyrinth)</h1>
<p class="meta">Generated: """ + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + f"""<br>
Samples per difficulty: 30 | Difficulties: Easy (10e/12ops), Medium (15e/25ops), Hard (20e/35ops)<br>
Models tested: {len(sorted_models)} | Total successful evaluations: {len(results)}</p>
"""]

    # Leaderboard
    html.append("<h2>Leaderboard — Average Fidelity Score</h2>")
    html.append("<table><tr><th>#</th><th>Model</th>")
    for d in DIFFICULTIES:
        p = DIFFICULTY_PARAMS[d]
        html.append(f"<th>{d}<br><small>({p['entities']}e, {p['operations']}ops)</small></th>")
    html.append("<th>Overall</th><th>Samples</th></tr>")

    for rank, model in enumerate(sorted_models, 1):
        html.append(f"<tr><td class='rank'>{rank}</td><td style='text-align:left;font-weight:bold'>{model}</td>")
        all_s = []
        for d in DIFFICULTIES:
            scores = agg[model].get(d, [])
            if scores:
                avg = statistics.mean(scores)
                all_s.extend(scores)
                css = "score-high" if avg >= 0.7 else "score-mid" if avg >= 0.3 else "score-low"
                html.append(f'<td class="{css}">{avg:.3f}</td>')
            else:
                html.append("<td>—</td>")
        overall = statistics.mean(all_s) if all_s else 0
        css = "score-high" if overall >= 0.7 else "score-mid" if overall >= 0.3 else "score-low"
        html.append(f'<td class="{css}">{overall:.3f}</td>')
        html.append(f'<td>{model_counts[model]}</td></tr>')

    html.append("</table>")

    # Mismatch table
    html.append("<h2>Average Identity Mismatches per Challenge</h2>")
    html.append("<table><tr><th>#</th><th>Model</th>")
    for d in DIFFICULTIES:
        html.append(f"<th>{d}</th>")
    html.append("<th>Overall</th></tr>")

    for rank, model in enumerate(sorted_models, 1):
        html.append(f"<tr><td class='rank'>{rank}</td><td style='text-align:left;font-weight:bold'>{model}</td>")
        all_mm = []
        for d in DIFFICULTIES:
            mm = mismatch_agg.get(model, {}).get(d, [])
            if mm:
                avg_mm = statistics.mean(mm)
                all_mm.extend(mm)
                css = "score-high" if avg_mm < 1 else "score-mid" if avg_mm < 5 else "score-low"
                html.append(f'<td class="{css}">{avg_mm:.1f}</td>')
            else:
                html.append("<td>—</td>")
        overall_mm = statistics.mean(all_mm) if all_mm else 0
        css = "score-high" if overall_mm < 1 else "score-mid" if overall_mm < 5 else "score-low"
        html.append(f'<td class="{css}">{overall_mm:.1f}</td></tr>')

    html.append("</table>")

    # Per-difficulty detail tables
    for d in DIFFICULTIES:
        p = DIFFICULTY_PARAMS[d]
        html.append(f"<h2>{d} — Per-Challenge Scores ({p['entities']} entities, {p['operations']} ops)</h2>")
        html.append("<table><tr><th>Challenge</th>")
        for m in sorted_models:
            short = m[:15]
            html.append(f"<th><small>{short}</small></th>")
        html.append("</tr>")

        by_challenge = {}
        for r in results:
            if r["difficulty"] == d:
                ci = r["challenge_idx"]
                by_challenge.setdefault(ci, {})[r["model"]] = r["fidelity_score"]

        for ci in sorted(by_challenge.keys()):
            html.append(f"<tr><td>#{ci}</td>")
            for m in sorted_models:
                score = by_challenge[ci].get(m)
                if score is not None:
                    css = "score-high" if score >= 0.7 else "score-mid" if score >= 0.3 else "score-low"
                    html.append(f'<td class="{css}">{score:.2f}</td>')
                else:
                    html.append("<td>—</td>")
            html.append("</tr>")
        html.append("</table>")

    html.append("</body></html>")

    report_path = os.path.join(RUN_DIR, "pillar2_report.html")
    with open(report_path, "w") as f:
        f.write("\n".join(html))
    print(f"Report written to {report_path}")


def update_context_md(results):
    # Quick stats
    models = sorted(set(r["model"] for r in results))
    content = f"""# Pillar 2 — Entity Stability Full Benchmark

## Overview

This directory contains the full Pillar 2 (Entity Stability / Identity Labyrinth) benchmark.
The Auditor generates challenges with visually similar entity identifiers and swap/modify operations.
Each Technician model must track all entities through the operations and produce correct final states.

## Configuration

- **Auditor model**: us.anthropic.claude-opus-4-6-v1
- **Samples per difficulty**: 30
- **Region**: us-east-2
- **Last updated**: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
- **Total successful evaluations**: {len(results)}

## Difficulty Levels

- **Easy**: 10 entities, 12 operations
- **Medium**: 15 entities, 25 operations
- **Hard**: 20 entities, 35 operations

## Models Tested ({len(models)})

{chr(10).join(f'- {m}' for m in models)}

## Directory Structure

```
output/pillar2_full/
  context.md              — This file
  pillar2_report.html     — HTML report with leaderboard and per-challenge scores
  all_results.json        — Raw results for all evaluations
  challenges/
    Easy/                 — 30 challenge JSONs
    Medium/               — 30 challenge JSONs
    Hard/                 — 30 challenge JSONs
  results/
    <model_id>/           — Per-model result JSONs
  raw_outputs/
    <model_id>/           — Raw model response text files
```

## Scoring

- Fidelity_Score = correct_entities / total_entities (0.0 to 1.0)
- IDENTITY_MISMATCH flagged when Alpha/Aleph (or similar) confusion detected
- ABSOLUTE_HALLUCINATION flagged when model fabricates non-existent entity identifiers

## Notes

- DeepSeek V3.2 and Qwen3 Next 80B have incomplete results due to persistent Bedrock read timeouts on Medium/Hard difficulty
- All other models have complete results across all 90 challenges
"""
    with open(os.path.join(RUN_DIR, "context.md"), "w") as f:
        f.write(content)
    print("context.md updated")


if __name__ == "__main__":
    results = load_results()
    print(f"Loaded {len(results)} successful results for {len(set(r['model'] for r in results))} current models")
    generate_report(results)
    update_context_md(results)

    # Also save filtered all_results.json
    with open(os.path.join(RUN_DIR, "all_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"all_results.json updated with {len(results)} entries")
