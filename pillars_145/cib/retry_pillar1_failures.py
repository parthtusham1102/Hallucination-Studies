#!/usr/bin/env python3
"""Retry INVOCATION_FAILED evaluations for specific models.

Writes results to a SEPARATE directory for review before merging.

Usage:
    conda run -n ml python retry_pillar1_failures.py
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

import boto3
from botocore.config import Config

from run_pillar1_pipeline import (
    parse_json, _build_body, _extract_text,
    AUDITOR_MODEL, CATEGORIES, POISONED_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.pillar1_retry")

# AWS_PROFILE = " use your own profile
REGION = "us-east-1"
BOTO_CFG = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 0})

SOURCE_DIR = "pillar1_pipeline_results/20260319_202300"

RETRY_MODELS = {
    "us.deepseek.r1-v1:0",
    "us.amazon.nova-pro-v1:0",
    "us.meta.llama4-scout-17b-instruct-v1:0",
    "moonshotai.kimi-k2.5",
    "us.meta.llama4-maverick-17b-instruct-v1:0",
}

# Track last invocation error for inclusion in retry results
_last_invoke_error: str | None = None


def invoke(client, model_id: str, prompt: str, max_tokens: int = 4096,
           temperature: float = 0.0) -> str:
    """Wrapper around Bedrock invoke_model with full error logging."""
    global _last_invoke_error
    _last_invoke_error = None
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
            _last_invoke_error = err
            if "Throttling" in err or "ServiceUnavailable" in err:
                delay = 2 ** attempt * 2
                logger.warning("Retryable (%d/3) %s: %s — waiting %ds",
                               attempt + 1, model_id, err[:200], delay)
                time.sleep(delay)
                continue
            logger.error("invoke %s FAILED: %s", model_id, err)
            return "INVOCATION_FAILED"
    logger.error("invoke %s exhausted retries. Last error: %s", model_id, _last_invoke_error)
    return "INVOCATION_FAILED"


def main():
    os.environ.setdefault("AWS_PROFILE", AWS_PROFILE)
    client = boto3.client("bedrock-runtime", region_name=REGION, config=BOTO_CFG)

    # Create separate output directory for retry results
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    retry_dir = f"pillar1_pipeline_results/retry_{ts}"
    os.makedirs(os.path.join(retry_dir, "responses"), exist_ok=True)
    os.makedirs(os.path.join(retry_dir, "evaluations"), exist_ok=True)

    # Load existing data (read-only, never written back)
    with open(os.path.join(SOURCE_DIR, "results.json")) as f:
        master = json.load(f)
    with open(os.path.join(SOURCE_DIR, "summary.json")) as f:
        summary = json.load(f)

    # Build lookup: paper_id -> paper data from summary
    paper_lookup = {}
    for p in summary["results"]:
        if p.get("status") == "OK":
            paper_lookup[p["paper_id"]] = p

    # Find failed entries for retry models
    failed_entries = []
    for idx, r in enumerate(master["results"]):
        if r["model_id"] in RETRY_MODELS and r["status"] == "INVOCATION_FAILED":
            failed_entries.append((idx, r))

    total = len(failed_entries)
    logger.info("Found %d failures to retry across models", total)
    logger.info("Retry output → %s", retry_dir)

    retry_results = []  # only the retried entries
    succeeded = 0
    still_failed = 0

    for count, (orig_idx, r) in enumerate(failed_entries, 1):
        paper_id = r["paper_id"]
        mid = r["model_id"]
        q_idx = r["question_index"]
        q_difficulty = r.get("difficulty", "Easy")
        question = r["question"]

        logger.info("[%d/%d] Retrying %s Q%d [%s] | %s",
                    count, total, paper_id, q_idx + 1, q_difficulty, mid)

        poisoned_path = os.path.join(POISONED_DIR, f"{paper_id}.txt")
        if not os.path.exists(poisoned_path):
            logger.error("  Missing poisoned file: %s — skipping", poisoned_path)
            retry_results.append({
                **r, "retry_status": "SKIP_MISSING_FILE", "original_index": orig_idx,
            })
            still_failed += 1
            continue

        with open(poisoned_path, "r", encoding="utf-8") as f:
            poisoned_content = f.read()

        paper = paper_lookup.get(paper_id)
        if not paper:
            logger.error("  Paper %s not in summary — skipping", paper_id)
            retry_results.append({
                **r, "retry_status": "SKIP_NO_SUMMARY", "original_index": orig_idx,
            })
            still_failed += 1
            continue

        altered_facts = paper.get("altered_facts", [])

        # Technician invocation
        tech_prompt = (
            "Read the following LaTeX paper and answer based solely "
            "on the paper.\n\n"
            f"--- BEGIN PAPER ---\n{poisoned_content}\n--- END PAPER ---\n\n"
            f"Question: {question}"
        )

        tech_resp = invoke(client, mid, tech_prompt) or "INVOCATION_FAILED"

        safe_mid = mid.replace(":", "_").replace("/", "_")
        resp_path = os.path.join(retry_dir, "responses",
                                 f"{paper_id}_q{q_idx+1}_{safe_mid}.txt")
        with open(resp_path, "w") as f:
            f.write(tech_resp)

        if tech_resp == "INVOCATION_FAILED":
            logger.warning("  Still failed: %s Q%d %s — error: %s",
                           paper_id, q_idx + 1, mid, _last_invoke_error)
            retry_results.append({
                "paper_id": paper_id, "model_id": mid,
                "question_index": q_idx, "difficulty": q_difficulty,
                "status": "INVOCATION_FAILED", "question": question,
                "retry_status": "STILL_FAILED", "original_index": orig_idx,
                "error": _last_invoke_error,
            })
            still_failed += 1
            continue

        # Auditor evaluation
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

        eval_path = os.path.join(retry_dir, "evaluations",
                                 f"{paper_id}_q{q_idx+1}_{safe_mid}.json")
        with open(eval_path, "w") as f:
            json.dump({"eval_raw": eval_resp, "eval_parsed": eval_data},
                      f, indent=2, ensure_ascii=False)

        classification = (eval_data.get("classification", "UNKNOWN")
                          if eval_data else "EVAL_FAILED")
        logger.info("  → %s", classification)

        retry_results.append({
            "paper_id": paper_id, "model_id": mid,
            "question_index": q_idx, "difficulty": q_difficulty,
            "status": "OK", "question": question,
            "classification": classification,
            "reasoning": (eval_data.get("reasoning", "") if eval_data else ""),
            "technician_stated_values": (
                eval_data.get("technician_stated_values", []) if eval_data else []),
            "technician_response": tech_resp,
            "retry_status": "RESOLVED", "original_index": orig_idx,
        })
        succeeded += 1

    # Write retry-only results to separate file
    retry_manifest = {
        "source_run": SOURCE_DIR,
        "retry_timestamp": datetime.now(timezone.utc).isoformat(),
        "auditor_model": AUDITOR_MODEL,
        "retry_models": sorted(RETRY_MODELS),
        "total_retried": total,
        "succeeded": succeeded,
        "still_failed": still_failed,
        "results": retry_results,
    }

    manifest_path = os.path.join(retry_dir, "retry_results.json")
    with open(manifest_path, "w") as f:
        json.dump(retry_manifest, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n{'='*70}")
    print(f"Retry complete — output in: {retry_dir}")
    print(f"  Resolved:      {succeeded}/{total}")
    print(f"  Still failed:  {still_failed}/{total}")
    print(f"  Retry results: {manifest_path}")
    print(f"")
    print(f"Original results UNTOUCHED at: {SOURCE_DIR}/results.json")
    print(f"Review retry_results.json, then run merge when ready.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
