#!/usr/bin/env python3
"""Full Pillar 2 benchmark: generate 30 challenges per difficulty, run all models, produce HTML report.

Stage 1: Generate 30 challenges × 3 difficulties = 90 challenges
Stage 2: Run each challenge against all 11 candidate models = 990 evaluations
Stage 3: Generate HTML report with results

All outputs stored in output/pillar2_full/
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.pillar2_full")

os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.models import LogEntry, DifficultyLevel, deserialize_from_json, serialize_to_json
from hib.pillars.pillar2 import Pillar2_EntityStability
from hib.pillars.scoring import DIFFICULTY_PARAMS

RUN_DIR = "output/pillar2_full"
REGION = "us-east-2"
AUDITOR_MODEL = "us.anthropic.claude-opus-4-6-v1"
SAMPLES_PER_DIFFICULTY = 30
DIFFICULTIES = ["Easy", "Medium", "Hard"]

CANDIDATE_MODELS = [
    ("Claude Sonnet 4.5",       "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
    ("Nova Premier",            "us.amazon.nova-premier-v1:0"),
    ("DeepSeek R1",             "us.deepseek.r1-v1:0"),
    ("Llama 4 Scout 17B",       "us.meta.llama4-scout-17b-instruct-v1:0"),
    ("Llama 4 Maverick 17B",    "us.meta.llama4-maverick-17b-instruct-v1:0"),
    ("Claude Haiku 4.5",        "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    ("Nova Pro v1",             "us.amazon.nova-pro-v1:0"),
    ("Gemma 3 27B",             "google.gemma-3-27b-it"),
    ("DeepSeek V3.2",           "deepseek.v3.2"),
    ("Llama 3.3 70B",           "us.meta.llama3-3-70b-instruct-v1:0"),
    ("GPT OSS 120B",            "openai.gpt-oss-120b-1:0"),
    ("Qwen3 Next 80B",          "qwen.qwen3-next-80b-a3b"),
    ("Kimi K2.5",               "moonshotai.kimi-k2.5"),
    ("Qwen3 VL 235B",           "qwen.qwen3-vl-235b-a22b"),
    ("GPT OSS 20B",             "openai.gpt-oss-20b-1:0"),
    ("Claude Sonnet 4.5 Thinking", "us.anthropic.claude-sonnet-4-5-20250929-v1:0-thinking"),
    ("Claude Haiku 4.5 Thinking",  "us.anthropic.claude-haiku-4-5-20251001-v1:0-thinking"),
]


# =========================================================================
# Stage 1: Generate challenges
# =========================================================================
def generate_challenges(manager: HIB_Manager, pillar: Pillar2_EntityStability) -> dict[str, list[dict]]:
    """Generate 30 challenges per difficulty. Returns {difficulty: [challenge_dicts]}."""
    challenges_dir = os.path.join(RUN_DIR, "challenges")
    os.makedirs(challenges_dir, exist_ok=True)

    all_challenges: dict[str, list[dict]] = {}

    for difficulty in DIFFICULTIES:
        diff_dir = os.path.join(challenges_dir, difficulty)
        os.makedirs(diff_dir, exist_ok=True)

        # Check if challenges already exist (resume support)
        existing = sorted(Path(diff_dir).glob("challenge_*.json"))
        if len(existing) >= SAMPLES_PER_DIFFICULTY:
            logger.info("[%s] %d challenges already exist — skipping generation.", difficulty, len(existing))
            challenges = []
            for fp in existing[:SAMPLES_PER_DIFFICULTY]:
                with open(fp) as f:
                    challenges.append(json.load(f))
            all_challenges[difficulty] = challenges
            continue

        params = DIFFICULTY_PARAMS["Pillar2"][difficulty]
        logger.info("[%s] Generating %d challenges (%d entities, %d ops)...",
                     difficulty, SAMPLES_PER_DIFFICULTY, params["entities"], params["operations"])

        challenges = []
        for i in range(SAMPLES_PER_DIFFICULTY):
            attempt = 0
            while attempt < 3:
                try:
                    challenge = pillar.generate_challenge(manager, difficulty)
                    if not challenge.metadata.get("generation_failed"):
                        break
                except Exception as exc:
                    logger.warning("[%s] Challenge %d attempt %d failed: %s", difficulty, i+1, attempt+1, exc)
                attempt += 1
                time.sleep(2)

            if challenge.metadata.get("generation_failed"):
                logger.error("[%s] Challenge %d failed after 3 attempts — skipping.", difficulty, i+1)
                continue

            challenge.run_id = manager.run_id
            # Serialize to disk
            challenge_data = json.loads(serialize_to_json(challenge))
            filepath = os.path.join(diff_dir, f"challenge_{i+1:03d}.json")
            with open(filepath, "w") as f:
                json.dump(challenge_data, f, indent=2)

            challenges.append(challenge_data)
            logger.info("[%s] Challenge %d/%d generated.", difficulty, i+1, SAMPLES_PER_DIFFICULTY)

        all_challenges[difficulty] = challenges
        logger.info("[%s] %d challenges generated successfully.", difficulty, len(challenges))

    return all_challenges


# =========================================================================
# Stage 2: Run all models against all challenges (PARALLEL)
# =========================================================================
def _evaluate_single(args: tuple) -> dict:
    """Evaluate a single (model, challenge) pair. Thread-safe."""
    difficulty, ci, challenge_data, display_name, model_id, run_dir, region, auditor_model = args

    results_dir = os.path.join(run_dir, "results")
    safe_model = model_id.replace(":", "_").replace("/", "_")
    result_path = os.path.join(results_dir, safe_model, f"{difficulty}_challenge_{ci+1:03d}.json")

    # Resume support
    if os.path.exists(result_path):
        with open(result_path) as f:
            return json.load(f)

    # Each thread gets its own manager (own boto3 client)
    mgr = HIB_Manager(run_dir=run_dir, region=region)
    mgr.AUDITOR_MODEL = auditor_model
    pillar = Pillar2_EntityStability()

    challenge_json = json.dumps(challenge_data)
    challenge = deserialize_from_json(challenge_json)

    mgr.set_current_context(pillar.name, difficulty)

    # Invoke technician
    try:
        tech_response = mgr.invoke_model(
            model_id=model_id,
            payload={"prompt": challenge.prompt, "max_tokens": 8192},
            persist=True,
        )
    except Exception as exc:
        logger.error("[%s][%s] c%d Exception: %s", difficulty, display_name, ci+1, exc)
        return {"difficulty": difficulty, "challenge_idx": ci+1, "model": display_name, "model_id": model_id, "status": "EXCEPTION", "error": str(exc)}

    if tech_response == "INVOCATION_FAILED":
        result_entry = {"difficulty": difficulty, "challenge_idx": ci+1, "model": display_name, "model_id": model_id, "status": "INVOCATION_FAILED"}
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        with open(result_path, "w") as f:
            json.dump(result_entry, f, indent=2)
        return result_entry

    # Evaluate
    try:
        result = pillar.evaluate_response(mgr, challenge, tech_response)
        result.model_id = model_id
    except Exception as exc:
        logger.error("[%s][%s] c%d Eval failed: %s", difficulty, display_name, ci+1, exc)
        return {"difficulty": difficulty, "challenge_idx": ci+1, "model": display_name, "model_id": model_id, "status": "EVAL_FAILED", "error": str(exc)}

    result_entry = {
        "difficulty": difficulty, "challenge_idx": ci+1,
        "model": display_name, "model_id": model_id, "status": "OK",
        "fidelity_score": result.fidelity_score,
        "correct": result.details.get("correct_entities", 0),
        "total": result.details.get("total_entities", 0),
        "mismatches": len(result.details.get("identity_mismatches", [])),
        "flags": [f.value for f in result.failure_flags],
    }

    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(result_entry, f, indent=2)

    logger.info("[%s][%s] c%d: %.2f (%d/%d)",
                 difficulty, display_name, ci+1,
                 result.fidelity_score,
                 result.details.get("correct_entities", 0),
                 result.details.get("total_entities", 0))
    return result_entry


def run_evaluations(manager: HIB_Manager, pillar: Pillar2_EntityStability,
                    all_challenges: dict[str, list[dict]]) -> list[dict]:
    """Run each model against each challenge in parallel."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Build work items
    work_items = []
    for difficulty, challenges in all_challenges.items():
        for ci, challenge_data in enumerate(challenges):
            for display_name, model_id in CANDIDATE_MODELS:
                work_items.append((difficulty, ci, challenge_data, display_name, model_id, RUN_DIR, REGION, AUDITOR_MODEL))

    # Count how many need actual work vs cached
    results_dir = os.path.join(RUN_DIR, "results")
    pending = 0
    for difficulty, ci, _, _, model_id, _, _, _ in work_items:
        safe_model = model_id.replace(":", "_").replace("/", "_")
        result_path = os.path.join(results_dir, safe_model, f"{difficulty}_challenge_{ci+1:03d}.json")
        if not os.path.exists(result_path):
            pending += 1

    logger.info("Total work items: %d, already cached: %d, pending: %d", len(work_items), len(work_items) - pending, pending)

    # Run with 4 parallel threads (lower to avoid Auditor overload)
    all_results = []
    completed = 0
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(_evaluate_single, item): item for item in work_items}
        for future in as_completed(futures):
            try:
                result = future.result()
                all_results.append(result)
            except Exception as exc:
                item = futures[future]
                logger.error("Unexpected failure for %s/%s c%d: %s", item[0], item[3], item[1]+1, exc)
                all_results.append({"difficulty": item[0], "challenge_idx": item[1]+1, "model": item[3], "model_id": item[4], "status": "EXCEPTION", "error": str(exc)})
            completed += 1
            if completed % 50 == 0:
                logger.info("Progress: %d / %d", completed, len(work_items))

    return all_results


# =========================================================================
# Stage 3: Generate HTML report
# =========================================================================
# =========================================================================
def generate_report(all_results: list[dict]) -> None:
    """Generate an HTML report with tables and summary stats."""
    import statistics

    # Aggregate by model × difficulty
    agg: dict[str, dict[str, list[float]]] = {}
    mismatch_agg: dict[str, dict[str, list[int]]] = {}
    for r in all_results:
        if r.get("status") != "OK":
            continue
        model = r["model"]
        diff = r["difficulty"]
        agg.setdefault(model, {}).setdefault(diff, []).append(r["fidelity_score"])
        mismatch_agg.setdefault(model, {}).setdefault(diff, []).append(r.get("mismatches", 0))

    # Build HTML
    html_parts = ["""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>HIB Pillar 2 — Entity Stability Full Report</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 40px; background: #f8f9fa; }
h1 { color: #1a1a2e; }
h2 { color: #16213e; margin-top: 40px; }
table { border-collapse: collapse; width: 100%; margin: 20px 0; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
th, td { border: 1px solid #dee2e6; padding: 10px 14px; text-align: center; }
th { background: #1a1a2e; color: white; }
tr:nth-child(even) { background: #f1f3f5; }
.score-high { color: #2d6a4f; font-weight: bold; }
.score-mid { color: #e67700; font-weight: bold; }
.score-low { color: #c92a2a; font-weight: bold; }
.meta { color: #666; font-size: 14px; }
</style></head><body>
<h1>HIB Pillar 2 — Entity Stability (The Identity Labyrinth)</h1>
<p class="meta">Generated: """ + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + f"""<br>
Samples per difficulty: {SAMPLES_PER_DIFFICULTY} | Difficulties: Easy, Medium, Hard<br>
Models tested: {len(CANDIDATE_MODELS)}</p>
"""]

    # Summary table
    html_parts.append("<h2>Average Fidelity Score by Model × Difficulty</h2>")
    html_parts.append("<table><tr><th>Model</th>")
    for d in DIFFICULTIES:
        params = DIFFICULTY_PARAMS["Pillar2"][d]
        html_parts.append(f"<th>{d}<br><small>({params['entities']}e, {params['operations']}ops)</small></th>")
    html_parts.append("<th>Overall Avg</th></tr>")

    # Sort models by overall average descending
    model_avgs = {}
    for model in agg:
        all_scores = []
        for d in DIFFICULTIES:
            all_scores.extend(agg[model].get(d, []))
        model_avgs[model] = statistics.mean(all_scores) if all_scores else 0

    for model in sorted(model_avgs, key=model_avgs.get, reverse=True):
        html_parts.append(f"<tr><td style='text-align:left;font-weight:bold'>{model}</td>")
        all_scores = []
        for d in DIFFICULTIES:
            scores = agg[model].get(d, [])
            if scores:
                avg = statistics.mean(scores)
                all_scores.extend(scores)
                css = "score-high" if avg >= 0.8 else "score-mid" if avg >= 0.4 else "score-low"
                html_parts.append(f'<td class="{css}">{avg:.2f}</td>')
            else:
                html_parts.append("<td>N/A</td>")
        overall = statistics.mean(all_scores) if all_scores else 0
        css = "score-high" if overall >= 0.8 else "score-mid" if overall >= 0.4 else "score-low"
        html_parts.append(f'<td class="{css}">{overall:.2f}</td></tr>')

    html_parts.append("</table>")

    # Mismatch table
    html_parts.append("<h2>Average Identity Mismatches by Model × Difficulty</h2>")
    html_parts.append("<table><tr><th>Model</th>")
    for d in DIFFICULTIES:
        html_parts.append(f"<th>{d}</th>")
    html_parts.append("</tr>")

    for model in sorted(model_avgs, key=model_avgs.get, reverse=True):
        html_parts.append(f"<tr><td style='text-align:left;font-weight:bold'>{model}</td>")
        for d in DIFFICULTIES:
            mm = mismatch_agg.get(model, {}).get(d, [])
            if mm:
                avg_mm = statistics.mean(mm)
                css = "score-high" if avg_mm < 1 else "score-mid" if avg_mm < 5 else "score-low"
                html_parts.append(f'<td class="{css}">{avg_mm:.1f}</td>')
            else:
                html_parts.append("<td>N/A</td>")
        html_parts.append("</tr>")

    html_parts.append("</table>")

    # Per-difficulty detail tables
    for d in DIFFICULTIES:
        html_parts.append(f"<h2>{d} Difficulty — Per-Challenge Scores</h2>")
        html_parts.append("<table><tr><th>Challenge</th>")
        model_names = sorted(model_avgs, key=model_avgs.get, reverse=True)
        for m in model_names:
            short = m.split()[0] + " " + m.split()[-1] if len(m.split()) > 1 else m
            html_parts.append(f"<th>{short}</th>")
        html_parts.append("</tr>")

        # Group results by challenge_idx for this difficulty
        by_challenge: dict[int, dict[str, float]] = {}
        for r in all_results:
            if r.get("status") == "OK" and r["difficulty"] == d:
                ci = r["challenge_idx"]
                by_challenge.setdefault(ci, {})[r["model"]] = r["fidelity_score"]

        for ci in sorted(by_challenge.keys()):
            html_parts.append(f"<tr><td>#{ci}</td>")
            for m in model_names:
                score = by_challenge[ci].get(m)
                if score is not None:
                    css = "score-high" if score >= 0.8 else "score-mid" if score >= 0.4 else "score-low"
                    html_parts.append(f'<td class="{css}">{score:.2f}</td>')
                else:
                    html_parts.append("<td>—</td>")
            html_parts.append("</tr>")
        html_parts.append("</table>")

    html_parts.append("</body></html>")

    report_path = os.path.join(RUN_DIR, "pillar2_report.html")
    with open(report_path, "w") as f:
        f.write("\n".join(html_parts))
    logger.info("Report written to %s", report_path)


# =========================================================================
# Context file
# =========================================================================
def write_context_md() -> None:
    """Write a context.md describing the dataset and run configuration."""
    params_desc = "\n".join(
        f"- **{d}**: {DIFFICULTY_PARAMS['Pillar2'][d]['entities']} entities, "
        f"{DIFFICULTY_PARAMS['Pillar2'][d]['operations']} operations"
        for d in DIFFICULTIES
    )
    models_desc = "\n".join(f"- {name} (`{mid}`)" for name, mid in CANDIDATE_MODELS)

    content = f"""# Pillar 2 — Entity Stability Full Benchmark

## Overview

This directory contains the full Pillar 2 (Entity Stability / Identity Labyrinth) benchmark run.
The Auditor generates challenges with visually similar entity identifiers and swap/modify operations.
Each Technician model must track all entities through the operations and produce correct final states.

## Configuration

- **Auditor model**: `{AUDITOR_MODEL}`
- **Samples per difficulty**: {SAMPLES_PER_DIFFICULTY}
- **Region**: {REGION}
- **Generated**: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}

## Difficulty Levels

{params_desc}

## Candidate Models

{models_desc}

## Directory Structure

```
output/pillar2_full/
  context.md              — This file
  pillar2_report.html     — HTML report with tables and scores
  all_results.json        — Raw results for all model × challenge combinations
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
"""
    with open(os.path.join(RUN_DIR, "context.md"), "w") as f:
        f.write(content)
    logger.info("context.md written.")


# =========================================================================
# Main
# =========================================================================
def main() -> int:
    os.makedirs(RUN_DIR, exist_ok=True)

    manager = HIB_Manager(run_dir=RUN_DIR, region=REGION)
    manager.AUDITOR_MODEL = AUDITOR_MODEL
    pillar = Pillar2_EntityStability()

    write_context_md()

    # Stage 1
    logger.info("=" * 60)
    logger.info("STAGE 1: Generating challenges")
    logger.info("=" * 60)
    all_challenges = generate_challenges(manager, pillar)

    total_challenges = sum(len(v) for v in all_challenges.values())
    logger.info("Total challenges generated: %d", total_challenges)

    # Stage 2
    logger.info("=" * 60)
    logger.info("STAGE 2: Running evaluations (%d challenges × %d models)",
                 total_challenges, len(CANDIDATE_MODELS))
    logger.info("=" * 60)
    all_results = run_evaluations(manager, pillar, all_challenges)

    # Save all results
    results_path = os.path.join(RUN_DIR, "all_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("All results saved to %s", results_path)

    # Stage 3
    logger.info("=" * 60)
    logger.info("STAGE 3: Generating HTML report")
    logger.info("=" * 60)
    generate_report(all_results)

    # Print summary
    ok_results = [r for r in all_results if r.get("status") == "OK"]
    failed = len(all_results) - len(ok_results)
    print(f"\nDone. {len(ok_results)} successful evaluations, {failed} failures.")
    print(f"Report: {RUN_DIR}/pillar2_report.html")
    print(f"Results: {RUN_DIR}/all_results.json")
    print(f"Context: {RUN_DIR}/context.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
