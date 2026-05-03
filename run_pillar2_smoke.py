#!/usr/bin/env python3
"""Smoke test: run Pillar 2 (Entity Stability) at Easy difficulty with real Bedrock.

Uses your-profile-name profile in us-east-2.
Outputs stored to output/pillar2/.
Verifies that Auditor challenge material AND Technician raw output are persisted to disk.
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
logger = logging.getLogger("hib.smoke_pillar2")

# Set AWS profile before any boto3 import
os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.store import ChallengeMaterialStore
from hib.logger import ResponseLogger
from hib.pillars.pillar2 import Pillar2_EntityStability

RUN_DIR = "output/pillar2"
REGION = "us-east-2"
DIFFICULTY = "Easy"
# Cheap model for smoke test
TECHNICIAN_MODEL = "us.anthropic.claude-3-5-haiku-20241022-v1:0"
AUDITOR_MODEL = "us.anthropic.claude-opus-4-6-v1"


def main() -> int:
    logger.info("=" * 60)
    logger.info("Pillar 2 Smoke Test — Entity Stability")
    logger.info("Region: %s | Difficulty: %s", REGION, DIFFICULTY)
    logger.info("Auditor: %s", AUDITOR_MODEL)
    logger.info("Technician: %s", TECHNICIAN_MODEL)
    logger.info("Output dir: %s", RUN_DIR)
    logger.info("=" * 60)

    # --- Init ---
    manager = HIB_Manager(run_dir=RUN_DIR, region=REGION)
    manager.AUDITOR_MODEL = AUDITOR_MODEL
    # Override technician list to just our one model
    manager.TECHNICIAN_MODELS = [TECHNICIAN_MODEL]

    store = ChallengeMaterialStore(RUN_DIR)
    response_logger = ResponseLogger(os.path.join(RUN_DIR, "responses.json"))
    pillar = Pillar2_EntityStability()

    # --- Step 1: Generate challenge via Auditor ---
    logger.info("[1/3] Generating challenge via Auditor...")
    challenge = pillar.generate_challenge(manager, DIFFICULTY)

    if challenge.metadata.get("generation_failed"):
        logger.error("Auditor generation failed. Metadata: %s", challenge.metadata)
        return 1

    logger.info("Challenge generated. Prompt length: %d chars", len(challenge.prompt))
    logger.info("Ground truth entities: %d", challenge.ground_truth.get("num_entities", 0))
    logger.info("Ground truth operations: %d", challenge.ground_truth.get("num_operations", 0))

    # Save challenge material to disk
    challenge.run_id = manager.run_id
    store.save(challenge)
    logger.info("Challenge material saved to disk.")

    # --- Step 2: Invoke Technician ---
    logger.info("[2/3] Invoking Technician %s...", TECHNICIAN_MODEL)
    manager.set_current_context(pillar.name, DIFFICULTY)
    tech_response = manager.invoke_model(
        model_id=TECHNICIAN_MODEL,
        payload={"prompt": challenge.prompt},
        persist=True,
    )

    if tech_response == "INVOCATION_FAILED":
        logger.error("Technician invocation failed.")
        return 1

    logger.info("Technician responded. Length: %d chars", len(tech_response))

    # --- Step 3: Evaluate via Auditor ---
    logger.info("[3/3] Evaluating response via Auditor...")
    result = pillar.evaluate_response(manager, challenge, tech_response)
    result.model_id = TECHNICIAN_MODEL

    # Save result to disk
    store.save_response(result)

    # Log via ResponseLogger
    from hib.models import LogEntry
    entry = LogEntry(
        timestamp=datetime.now(timezone.utc).isoformat(),
        model_id=TECHNICIAN_MODEL,
        pillar=pillar.name,
        difficulty=DIFFICULTY,
        run_id=manager.run_id,
        response_text=tech_response,
        fidelity_score=result.fidelity_score,
        failure_flags=[f.value for f in result.failure_flags],
    )
    response_logger.log(entry)
    response_logger.flush()

    # --- Verification: check files exist on disk ---
    logger.info("=" * 60)
    logger.info("VERIFICATION: Checking outputs on disk")
    logger.info("=" * 60)

    errors = []

    # 1. Challenge material JSON
    challenge_path = os.path.join(RUN_DIR, "challenges", f"Pillar2_EntityStability_{DIFFICULTY}.json")
    if os.path.exists(challenge_path):
        size = os.path.getsize(challenge_path)
        logger.info("[OK] Challenge material: %s (%d bytes)", challenge_path, size)
    else:
        logger.error("[FAIL] Challenge material NOT found: %s", challenge_path)
        errors.append("challenge material missing")

    # 2. Technician raw output
    safe_model = TECHNICIAN_MODEL.replace(":", "_").replace("/", "_")
    raw_path = os.path.join(RUN_DIR, "raw_outputs", safe_model, f"Pillar2_EntityStability_{DIFFICULTY}.txt")
    if os.path.exists(raw_path):
        size = os.path.getsize(raw_path)
        logger.info("[OK] Technician raw output: %s (%d bytes)", raw_path, size)
    else:
        logger.error("[FAIL] Technician raw output NOT found: %s", raw_path)
        errors.append("technician raw output missing")

    # 3. Result JSON
    result_path = os.path.join(RUN_DIR, "results", safe_model, f"Pillar2_EntityStability_{DIFFICULTY}.json")
    if os.path.exists(result_path):
        size = os.path.getsize(result_path)
        logger.info("[OK] Result JSON: %s (%d bytes)", result_path, size)
    else:
        logger.error("[FAIL] Result JSON NOT found: %s", result_path)
        errors.append("result JSON missing")

    # 4. ResponseLogger JSON
    responses_path = os.path.join(RUN_DIR, "responses.json")
    if os.path.exists(responses_path):
        size = os.path.getsize(responses_path)
        logger.info("[OK] ResponseLogger output: %s (%d bytes)", responses_path, size)
    else:
        logger.error("[FAIL] ResponseLogger output NOT found: %s", responses_path)
        errors.append("responses.json missing")

    # 5. Check Auditor raw output was NOT persisted (persist=False for Auditor calls)
    auditor_safe = AUDITOR_MODEL.replace(":", "_").replace("/", "_")
    auditor_raw_dir = os.path.join(RUN_DIR, "raw_outputs", auditor_safe)
    if os.path.exists(auditor_raw_dir):
        auditor_files = os.listdir(auditor_raw_dir)
        logger.info("[INFO] Auditor raw outputs dir exists with %d files: %s", len(auditor_files), auditor_files)
    else:
        logger.info("[INFO] Auditor raw outputs dir does not exist (expected — Auditor calls use persist=False)")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("SMOKE TEST RESULTS")
    print("=" * 60)
    print(f"  Fidelity Score: {result.fidelity_score:.2f}")
    print(f"  Correct entities: {result.details.get('correct_entities', '?')}/{result.details.get('total_entities', '?')}")
    print(f"  Identity mismatches: {result.details.get('identity_mismatches', [])}")
    print(f"  Failure flags: {[f.value for f in result.failure_flags] if result.failure_flags else 'none'}")
    print()

    if errors:
        print(f"  FAILURES: {errors}")
        return 1
    else:
        print("  All outputs verified on disk.")
        print(f"\n  Output directory: {RUN_DIR}/")
        print(f"    challenges/    — Auditor-generated challenge material (JSON)")
        print(f"    raw_outputs/   — Technician raw response text")
        print(f"    results/       — Scored results (JSON)")
        print(f"    responses.json — ResponseLogger structured log")
        return 0


if __name__ == "__main__":
    sys.exit(main())
