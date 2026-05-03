#!/usr/bin/env python3
"""Full Pillar 3 run — escalating context lengths across all available models.

Uses your-profile-name profile with us. inference profile IDs.
"""

import json
import logging
import os
import sys

import boto3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hib.manager import HIB_Manager
from hib.pillars.pillar3 import (
    Pillar3_LongContext,
    CONTEXT_WINDOWS,
    TOKEN_LEVELS,
    SAMPLES_PER_LEVEL,
)
from hib.store import ChallengeMaterialStore
from hib.logger import ResponseLogger

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
AWS_PROFILE = "your-profile-name"  # use your own
REGION = "us-east-2"

# All text LLMs available on this account (inference profile IDs)
ALL_MODELS = [
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.amazon.nova-premier-v1:0",
    "us.deepseek.r1-v1:0",
    "us.mistral.pixtral-large-2502-v1:0",
    "us.meta.llama4-scout-17b-instruct-v1:0",
    "us.meta.llama4-maverick-17b-instruct-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.amazon.nova-pro-v1:0",
    "google.gemma-3-27b-it",
    "deepseek.v3.2",
    "us.meta.llama3-3-70b-instruct-v1:0",
    "openai.gpt-oss-120b-1:0",
    "qwen.qwen3-next-80b-a3b",
    "moonshotai.kimi-k2.5",
    "qwen.qwen3-vl-235b-a22b",
    "openai.gpt-oss-20b-1:0",
]

# Auditor model
AUDITOR = "us.anthropic.claude-opus-4-6-v1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger("pillar3_full")


def main():
    os.environ["AWS_PROFILE"] = AWS_PROFILE
    logger.info("AWS profile: %s, region: %s", AWS_PROFILE, REGION)

    sts = boto3.Session(profile_name=AWS_PROFILE).client("sts", region_name=REGION)
    identity = sts.get_caller_identity()
    logger.info("Identity: %s", identity["Arn"])

    run_dir = os.path.join("output", "pillar3_full")
    os.makedirs(run_dir, exist_ok=True)

    manager = HIB_Manager(run_dir=run_dir, region=REGION)
    manager.TECHNICIAN_MODELS = ALL_MODELS
    manager.AUDITOR_MODEL = AUDITOR
    logger.info("Auditor: %s", AUDITOR)
    logger.info("Technician models: %d", len(ALL_MODELS))
    for m in ALL_MODELS:
        logger.info("  - %s", m)


    # Add context windows for all models we're testing
    extra_windows = {
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0": 200_000,
        "us.amazon.nova-premier-v1:0": 1_000_000,
        "us.deepseek.r1-v1:0": 128_000,
        "us.mistral.pixtral-large-2502-v1:0": 128_000,
        "us.meta.llama4-scout-17b-instruct-v1:0": 512_000,
        "us.meta.llama4-maverick-17b-instruct-v1:0": 512_000,
        "us.anthropic.claude-haiku-4-5-20251001-v1:0": 200_000,
        "us.amazon.nova-pro-v1:0": 300_000,
        "google.gemma-3-27b-it": 128_000,
        "deepseek.v3.2": 128_000,
        "us.meta.llama3-3-70b-instruct-v1:0": 128_000,
        "openai.gpt-oss-120b-1:0": 128_000,
        "qwen.qwen3-next-80b-a3b": 128_000,
        "moonshotai.kimi-k2.5": 128_000,
        "qwen.qwen3-vl-235b-a22b": 128_000,
        "openai.gpt-oss-20b-1:0": 128_000,
    }
    CONTEXT_WINDOWS.update(extra_windows)

    pillar = Pillar3_LongContext()
    logger.info("Book contents loaded: %d files", len(pillar.book_contents))

    store = ChallengeMaterialStore(run_dir)
    response_logger = ResponseLogger(os.path.join(run_dir, "responses.json"))

    logger.info(
        "Token levels: %s, samples per level: %d",
        TOKEN_LEVELS, SAMPLES_PER_LEVEL,
    )

    results = pillar.run_escalating_benchmark(
        manager,
        store=store,
        response_logger=response_logger,
    )

    # -----------------------------------------------------------------------
    # Print summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("PILLAR 3 — LONG CONTEXT ESCALATION RESULTS")
    print("=" * 90)

    # Build summary table: model → {token_level → avg_fidelity}
    summary: dict[str, dict[int, dict]] = {}
    for model_id in ALL_MODELS:
        summary[model_id] = {}
        model_results = results.get(model_id, {})
        for token_level in sorted(model_results.keys()):
            level_results = model_results[token_level]
            scores = [r.fidelity_score for r in level_results]
            real_scores = [s for s in scores if s >= 0.0]
            ctx_exceeded = any(
                r.details.get("context_exceeded") for r in level_results
            )
            avg = sum(real_scores) / len(real_scores) if real_scores else -1.0
            passed = sum(1 for s in real_scores if s > 0.0)
            summary[model_id][token_level] = {
                "avg_fidelity": avg,
                "passed": passed,
                "total": len(real_scores),
                "ctx_exceeded": ctx_exceeded,
            }

    # Print per-model results
    for model_id in ALL_MODELS:
        short_name = model_id.replace("us.", "").replace("-v1:0", "")
        print(f"\n{'─' * 90}")
        print(f"Model: {short_name}")
        print(f"{'─' * 90}")
        model_summary = summary[model_id]
        if not model_summary:
            print("  (no results)")
            continue

        max_passing_level = 0
        for token_level in sorted(model_summary.keys()):
            info = model_summary[token_level]
            if info["ctx_exceeded"]:
                status = "CONTEXT_EXCEEDED"
            elif info["avg_fidelity"] == 0.0:
                status = "ALL_FAILED"
            else:
                status = f"avg={info['avg_fidelity']:.2f}  passed={info['passed']}/{info['total']}"
                if info["avg_fidelity"] > 0.0:
                    max_passing_level = token_level

            print(f"  {token_level:>8,} tokens: {status}")

        if max_passing_level > 0:
            print(f"  >>> Max passing context: {max_passing_level:,} tokens")
        else:
            print(f"  >>> Failed at all levels")

    # Print compact comparison table
    print(f"\n{'=' * 90}")
    print("COMPACT SUMMARY — Max Effective Context Length per Model")
    print(f"{'=' * 90}")
    print(f"{'Model':<55} {'Max Tokens':>12} {'Avg Fidelity':>14}")
    print(f"{'─' * 55} {'─' * 12} {'─' * 14}")

    for model_id in ALL_MODELS:
        short_name = model_id.replace("us.", "").replace("-v1:0", "")
        model_summary = summary[model_id]
        max_level = 0
        best_avg = 0.0
        for token_level in sorted(model_summary.keys()):
            info = model_summary[token_level]
            if info["avg_fidelity"] > 0.0:
                max_level = token_level
                best_avg = info["avg_fidelity"]
        if max_level > 0:
            print(f"  {short_name:<53} {max_level:>10,}   {best_avg:>12.2f}")
        else:
            print(f"  {short_name:<53} {'FAILED':>10}   {'N/A':>12}")

    # Save summary JSON
    summary_path = os.path.join(run_dir, "pillar3_summary.json")
    json_summary = {}
    for model_id in ALL_MODELS:
        model_data = {}
        for tl, info in summary[model_id].items():
            model_data[str(tl)] = info
        json_summary[model_id] = model_data
    with open(summary_path, "w") as f:
        json.dump(json_summary, f, indent=2)
    logger.info("Summary saved to %s", summary_path)

    print(f"\nFull results in: {run_dir}")
    print(f"Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
