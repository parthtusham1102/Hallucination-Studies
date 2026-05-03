#!/usr/bin/env python3
"""Smoke test: run ALL candidate models against the already-generated Pillar 2 challenge.

Loads the challenge from output/pillar2/challenges/Pillar2_EntityStability_Easy.json
and invokes each Technician model. Stores raw outputs and evaluation results.

Uses your-profile-name profile in us-east-2.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.pillar2_all")

os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.store import ChallengeMaterialStore
from hib.logger import ResponseLogger
from hib.models import LogEntry, deserialize_from_json
from hib.pillars.pillar2 import Pillar2_EntityStability

RUN_DIR = "output/pillar2"
REGION = "us-east-2"
DIFFICULTY = "Easy"
AUDITOR_MODEL = "us.anthropic.claude-opus-4-6-v1"

# Map of logical name -> actual Bedrock invocable ID in us-east-2
# Some models need inference profile prefix, others are foundation model IDs
CANDIDATE_MODELS = [
    ("Claude Sonnet 4.5",       "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
    ("Claude Haiku 4.5",        "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    ("Llama 4 Scout 17B",       "us.meta.llama4-scout-17b-instruct-v1:0"),
    ("DeepSeek R1",             "us.deepseek.r1-v1:0"),
    ("DeepSeek V3.2",           "deepseek.v3.2"),
    ("Mistral Large 3 675B",    "mistral.mistral-large-3-675b-instruct"),
    ("Mistral Small 8B",        "mistral.ministral-3-8b-instruct"),
    ("Nova Pro v1",             "us.amazon.nova-pro-v1:0"),
    ("Qwen3 235B",              "qwen.qwen3-235b-a22b-2507-v1:0"),
    ("GPT OSS 120B",            "openai.gpt-oss-120b-1:0"),
    ("GPT OSS 20B",             "openai.gpt-oss-20b-1:0"),
]


def main() -> int:
    # --- Load existing challenge ---
    challenge_path = os.path.join(RUN_DIR, "challenges", "Pillar2_EntityStability_Easy.json")
    if not os.path.exists(challenge_path):
        logger.error("Challenge file not found: %s", challenge_path)
        return 1

    with open(challenge_path, "r", encoding="utf-8") as f:
        challenge = deserialize_from_json(f.read())

    logger.info("Loaded challenge: %d entities, %d operations, prompt=%d chars",
                challenge.ground_truth.get("num_entities", 0),
                challenge.ground_truth.get("num_operations", 0),
                len(challenge.prompt))

    # --- Init manager ---
    manager = HIB_Manager(run_dir=RUN_DIR, region=REGION)
    manager.AUDITOR_MODEL = AUDITOR_MODEL

    store = ChallengeMaterialStore(RUN_DIR)
    response_logger = ResponseLogger(os.path.join(RUN_DIR, "responses_all_models.json"))
    pillar = Pillar2_EntityStability()

    results_summary = []

    for display_name, model_id in CANDIDATE_MODELS:
        logger.info("=" * 60)
        logger.info("Testing: %s (%s)", display_name, model_id)
        logger.info("=" * 60)

        manager.set_current_context(pillar.name, DIFFICULTY)

        # --- Invoke Technician ---
        try:
            tech_response = manager.invoke_model(
                model_id=model_id,
                payload={"prompt": challenge.prompt},
                persist=True,
            )
        except Exception as exc:
            logger.error("[%s] Invocation exception: %s", display_name, exc)
            results_summary.append({
                "model": display_name,
                "model_id": model_id,
                "status": "EXCEPTION",
                "error": str(exc),
            })
            continue

        if tech_response == "INVOCATION_FAILED":
            logger.error("[%s] INVOCATION_FAILED", display_name)
            results_summary.append({
                "model": display_name,
                "model_id": model_id,
                "status": "INVOCATION_FAILED",
            })
            continue

        logger.info("[%s] Response received (%d chars)", display_name, len(tech_response))

        # --- Evaluate via Auditor ---
        try:
            result = pillar.evaluate_response(manager, challenge, tech_response)
            result.model_id = model_id
        except Exception as exc:
            logger.error("[%s] Evaluation exception: %s", display_name, exc)
            results_summary.append({
                "model": display_name,
                "model_id": model_id,
                "status": "EVALUATION_FAILED",
                "error": str(exc),
            })
            continue

        # Save result
        try:
            store.save_response(result)
        except Exception as exc:
            logger.warning("[%s] Failed to save result: %s", display_name, exc)

        # Log
        entry = LogEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_id=model_id,
            pillar=pillar.name,
            difficulty=DIFFICULTY,
            run_id=manager.run_id,
            response_text=tech_response[:2000],
            fidelity_score=result.fidelity_score,
            failure_flags=[f.value for f in result.failure_flags],
        )
        response_logger.log(entry)

        results_summary.append({
            "model": display_name,
            "model_id": model_id,
            "status": "OK",
            "fidelity_score": result.fidelity_score,
            "correct": result.details.get("correct_entities", "?"),
            "total": result.details.get("total_entities", "?"),
            "mismatches": len(result.details.get("identity_mismatches", [])),
            "flags": [f.value for f in result.failure_flags],
        })

        logger.info("[%s] Fidelity: %.2f (%s/%s correct), mismatches: %d",
                     display_name,
                     result.fidelity_score,
                     result.details.get("correct_entities", "?"),
                     result.details.get("total_entities", "?"),
                     len(result.details.get("identity_mismatches", [])))

    response_logger.flush()

    # --- Summary ---
    print("\n" + "=" * 70)
    print("PILLAR 2 SMOKE TEST — ALL MODELS")
    print("=" * 70)
    print(f"{'Model':<25} {'Status':<18} {'Score':<8} {'Correct':<10} {'Mismatches'}")
    print("-" * 70)
    for r in results_summary:
        status = r.get("status", "?")
        score = f"{r['fidelity_score']:.2f}" if "fidelity_score" in r else "N/A"
        correct = f"{r.get('correct', '?')}/{r.get('total', '?')}" if status == "OK" else "N/A"
        mismatches = str(r.get("mismatches", "N/A")) if status == "OK" else "N/A"
        print(f"  {r['model']:<23} {status:<18} {score:<8} {correct:<10} {mismatches}")
    print("=" * 70)

    # Save summary
    summary_path = os.path.join(RUN_DIR, "all_models_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2, default=str)
    print(f"\nFull summary: {summary_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
