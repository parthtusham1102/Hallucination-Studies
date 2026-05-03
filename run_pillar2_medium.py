#!/usr/bin/env python3
"""Generate a MEDIUM Pillar 2 challenge and run all candidate models against it.

Medium = 15 entities, 20 operations.
Outputs to output/pillar2_medium/.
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
logger = logging.getLogger("hib.pillar2_medium")

os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.store import ChallengeMaterialStore
from hib.logger import ResponseLogger
from hib.models import LogEntry
from hib.pillars.pillar2 import Pillar2_EntityStability

RUN_DIR = "output/pillar2_medium"
REGION = "us-east-2"
DIFFICULTY = "Medium"
AUDITOR_MODEL = "us.anthropic.claude-opus-4-6-v1"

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
    manager = HIB_Manager(run_dir=RUN_DIR, region=REGION)
    manager.AUDITOR_MODEL = AUDITOR_MODEL
    store = ChallengeMaterialStore(RUN_DIR)
    response_logger = ResponseLogger(os.path.join(RUN_DIR, "responses.json"))
    pillar = Pillar2_EntityStability()

    # --- Generate Medium challenge ---
    logger.info("Generating MEDIUM challenge (15 entities, 20 operations)...")
    challenge = pillar.generate_challenge(manager, DIFFICULTY)

    if challenge.metadata.get("generation_failed"):
        logger.error("Generation failed: %s", challenge.metadata)
        return 1

    challenge.run_id = manager.run_id
    store.save(challenge)
    logger.info("Challenge saved. Prompt: %d chars", len(challenge.prompt))

    # --- Run all models ---
    results_summary = []

    for display_name, model_id in CANDIDATE_MODELS:
        logger.info("Testing: %s", display_name)
        manager.set_current_context(pillar.name, DIFFICULTY)

        try:
            tech_response = manager.invoke_model(
                model_id=model_id,
                payload={"prompt": challenge.prompt, "max_tokens": 8192},
                persist=True,
            )
        except Exception as exc:
            logger.error("[%s] Exception: %s", display_name, exc)
            results_summary.append({"model": display_name, "model_id": model_id, "status": "EXCEPTION", "error": str(exc)})
            continue

        if tech_response == "INVOCATION_FAILED":
            logger.error("[%s] INVOCATION_FAILED", display_name)
            results_summary.append({"model": display_name, "model_id": model_id, "status": "INVOCATION_FAILED"})
            continue

        logger.info("[%s] Response: %d chars", display_name, len(tech_response))

        try:
            result = pillar.evaluate_response(manager, challenge, tech_response)
            result.model_id = model_id
            store.save_response(result)
        except Exception as exc:
            logger.error("[%s] Evaluation failed: %s", display_name, exc)
            results_summary.append({"model": display_name, "model_id": model_id, "status": "EVAL_FAILED", "error": str(exc)})
            continue

        entry = LogEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_id=model_id, pillar=pillar.name, difficulty=DIFFICULTY,
            run_id=manager.run_id, response_text=tech_response[:2000],
            fidelity_score=result.fidelity_score,
            failure_flags=[f.value for f in result.failure_flags],
        )
        response_logger.log(entry)

        results_summary.append({
            "model": display_name, "model_id": model_id, "status": "OK",
            "fidelity_score": result.fidelity_score,
            "correct": result.details.get("correct_entities", "?"),
            "total": result.details.get("total_entities", "?"),
            "mismatches": len(result.details.get("identity_mismatches", [])),
            "flags": [f.value for f in result.failure_flags],
        })
        logger.info("[%s] Fidelity: %.2f (%s/%s), mismatches: %d",
                     display_name, result.fidelity_score,
                     result.details.get("correct_entities", "?"),
                     result.details.get("total_entities", "?"),
                     len(result.details.get("identity_mismatches", [])))

    response_logger.flush()

    # --- Summary ---
    print("\n" + "=" * 75)
    print("PILLAR 2 — MEDIUM DIFFICULTY (15 entities, 20 operations)")
    print("=" * 75)
    print(f"{'Model':<25} {'Status':<18} {'Score':<8} {'Correct':<12} {'Mismatches'}")
    print("-" * 75)
    for r in results_summary:
        s = r.get("status", "?")
        score = f"{r['fidelity_score']:.2f}" if "fidelity_score" in r else "N/A"
        correct = f"{r.get('correct','?')}/{r.get('total','?')}" if s == "OK" else "N/A"
        mm = str(r.get("mismatches", "N/A")) if s == "OK" else "N/A"
        print(f"  {r['model']:<23} {s:<18} {score:<8} {correct:<12} {mm}")
    print("=" * 75)

    with open(os.path.join(RUN_DIR, "medium_summary.json"), "w") as f:
        json.dump(results_summary, f, indent=2, default=str)
    print(f"\nOutputs: {RUN_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
