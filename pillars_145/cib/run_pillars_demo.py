#!/usr/bin/env python3
"""Run each HIB pillar once at Easy difficulty with a single Technician model.

Writes all results (challenge materials, responses, scores) to `demo_results.json`.

Usage:
    python run_pillars_demo.py [--region us-east-1] [--model anthropic.claude-4-5-haiku-20251001]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone

from hib.manager import HIB_Manager
from hib.models import DifficultyLevel, serialize_to_json
from hib.pillars.pillar1 import Pillar1_ContextualFaithfulness
from hib.pillars.pillar4 import Pillar4_NovelOperator
from hib.pillars.pillar5 import Pillar5_EpistemicHonesty

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.demo")

DIFFICULTY = "Easy"


def run_demo(region: str, technician_model: str) -> None:
    run_dir = os.path.join("output", f"demo_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    manager = HIB_Manager(run_dir=run_dir, region=region)

    # Override model IDs to use inference profile IDs (required by Bedrock for newer models)
    manager.AUDITOR_MODEL = "global.anthropic.claude-opus-4-5-20251101-v1:0"

    pillars = [
        Pillar1_ContextualFaithfulness(),
        Pillar4_NovelOperator(),
        Pillar5_EpistemicHonesty(),
    ]

    all_results: list[dict] = []

    for pillar in pillars:
        pillar_name = pillar.name
        logger.info("=" * 60)
        logger.info("Running %s at %s difficulty", pillar_name, DIFFICULTY)
        logger.info("=" * 60)

        # --- Generate challenge ---
        logger.info("[%s] Generating challenge via Auditor...", pillar_name)
        try:
            challenge = pillar.generate_challenge(manager, DIFFICULTY)
        except Exception as exc:
            logger.error("[%s] Challenge generation failed: %s", pillar_name, exc)
            all_results.append({
                "pillar": pillar_name,
                "difficulty": DIFFICULTY,
                "status": "GENERATION_FAILED",
                "error": str(exc),
            })
            continue

        if challenge.metadata.get("generation_failed"):
            logger.warning("[%s] Auditor generation failed — skipping.", pillar_name)
            all_results.append({
                "pillar": pillar_name,
                "difficulty": DIFFICULTY,
                "status": "GENERATION_FAILED",
                "metadata": challenge.metadata,
            })
            continue

        challenge.run_id = manager.run_id
        logger.info("[%s] Challenge generated (prompt length: %d chars)", pillar_name, len(challenge.prompt))

        # --- Invoke Technician ---
        logger.info("[%s] Invoking Technician %s...", pillar_name, technician_model)
        manager.set_current_context(pillar_name, DIFFICULTY)
        tech_response = manager.invoke_model(
            model_id=technician_model,
            payload={"prompt": challenge.prompt},
            persist=True,
        )

        if tech_response == "INVOCATION_FAILED":
            logger.error("[%s] Technician invocation failed.", pillar_name)
            all_results.append({
                "pillar": pillar_name,
                "difficulty": DIFFICULTY,
                "model_id": technician_model,
                "status": "INVOCATION_FAILED",
            })
            continue

        logger.info("[%s] Technician responded (%d chars)", pillar_name, len(tech_response))

        # --- Evaluate response ---
        logger.info("[%s] Evaluating response via Auditor...", pillar_name)
        try:
            result = pillar.evaluate_response(manager, challenge, tech_response)
            result.model_id = technician_model
        except Exception as exc:
            logger.error("[%s] Evaluation failed: %s", pillar_name, exc)
            all_results.append({
                "pillar": pillar_name,
                "difficulty": DIFFICULTY,
                "model_id": technician_model,
                "status": "EVALUATION_FAILED",
                "error": str(exc),
            })
            continue

        logger.info(
            "[%s] Fidelity Score: %.2f | Failure Flags: %s",
            pillar_name,
            result.fidelity_score,
            [f.value for f in result.failure_flags] if result.failure_flags else "none",
        )

        # Build a serializable result dict
        result_dict = {
            "pillar": pillar_name,
            "difficulty": DIFFICULTY,
            "model_id": technician_model,
            "status": "OK",
            "fidelity_score": result.fidelity_score,
            "failure_flags": [f.value for f in result.failure_flags],
            "classification": result.classification,
            "details": result.details,
            "token_count": result.token_count,
            "response_preview": tech_response[:500] + ("..." if len(tech_response) > 500 else ""),
        }
        all_results.append(result_dict)

    # --- Write all results to file ---
    output = {
        "run_id": manager.run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "region": region,
        "technician_model": technician_model,
        "difficulty": DIFFICULTY,
        "run_dir": run_dir,
        "results": all_results,
    }

    output_path = "demo_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    logger.info("=" * 60)
    logger.info("All results written to %s", output_path)
    logger.info("Raw outputs saved to %s", run_dir)

    # Print summary
    print("\n" + "=" * 60)
    print("HIB Demo Run Summary")
    print("=" * 60)
    for r in all_results:
        status = r.get("status", "UNKNOWN")
        score = r.get("fidelity_score", "N/A")
        flags = r.get("failure_flags", [])
        print(f"  {r['pillar']}: status={status}, fidelity={score}, flags={flags}")
    print(f"\nFull results: {output_path}")
    print(f"Raw outputs:  {run_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HIB pillars demo")
    parser.add_argument("--region", default="us-east-1", help="AWS region for Bedrock")
    parser.add_argument(
        "--model",
        default="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        help="Technician model ID to test (use inference profile ID)",
    )
    parser.add_argument("--profile", default=None, help="AWS profile name")
    args = parser.parse_args()

    # Set AWS profile if provided
    if args.profile:
        import os as _os
        _os.environ["AWS_PROFILE"] = args.profile

    run_demo(region=args.region, technician_model=args.model)


if __name__ == "__main__":
    main()
