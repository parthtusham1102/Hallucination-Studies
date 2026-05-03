#!/usr/bin/env python3
"""Pipeline health check: 1K token simple needle for every model.

Tests streaming, chunk merging, response extraction, and evaluation.
Prints raw response length and first 200 chars to spot empty/broken responses.
"""

import json, logging, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.pillars.pillar3 import Pillar3_LongContext, CONTEXT_WINDOWS
import hib.pillars.pillar3 as p3

REGION = "us-east-2"
AUDITOR = "us.anthropic.claude-opus-4-6-v1"

MODELS = [
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.amazon.nova-premier-v1:0",
    "us.amazon.nova-pro-v1:0",
    "us.deepseek.r1-v1:0",
    "deepseek.v3.2",
    "us.meta.llama4-scout-17b-instruct-v1:0",
    "us.meta.llama4-maverick-17b-instruct-v1:0",
    "us.meta.llama3-3-70b-instruct-v1:0",
    "google.gemma-3-27b-it",
    "openai.gpt-oss-120b-1:0",
    "openai.gpt-oss-20b-1:0",
    "qwen.qwen3-next-80b-a3b",
    "moonshotai.kimi-k2.5",
    "qwen.qwen3-vl-235b-a22b",
]

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-8s %(name)s — %(message)s")


def short(m):
    return m.replace("us.", "").replace("-v1:0", "").replace("anthropic.", "").replace("amazon.", "")


def main():
    run_dir = "output/pillar3_pipeline_check"
    os.makedirs(run_dir, exist_ok=True)
    manager = HIB_Manager(run_dir=run_dir, region=REGION)
    manager.AUDITOR_MODEL = AUDITOR
    for m in MODELS:
        CONTEXT_WINDOWS[m] = 200_000
    CONTEXT_WINDOWS[AUDITOR] = 200_000

    pillar = Pillar3_LongContext()

    # Simple 1K token challenge, single needle at 50%, no decoys
    p3.TOKEN_LEVELS = [1_000]
    p3.NEEDLE_DEPTHS = [0.50]

    print("Building simple 1K challenge...")
    ch = pillar._build_challenge(manager, "Easy", 1_000, needle_depth=0.50)
    ch.run_id = manager.run_id
    gt = ch.ground_truth
    print(f"  Global_Key={gt['global_key_value']}, Answer={gt['correct_answer']}")
    print(f"  Prompt length: {len(ch.prompt)} chars")

    print(f"\n{'Model':<40} {'Resp Len':>10} {'Fid':>5} {'Val':>5} {'Eq':>4} {'Issue':>20}")
    print(f"{'─'*40} {'─'*10} {'─'*5} {'─'*5} {'─'*4} {'─'*20}")

    for model_id in MODELS:
        name = short(model_id)
        manager.set_current_context(pillar.name, "Easy")

        resp = manager.invoke_model(model_id=model_id, payload={"prompt": ch.prompt}, persist=False)

        if resp == "INVOCATION_FAILED":
            print(f"{name:<40} {'FAILED':>10} {'—':>5} {'—':>5} {'—':>4} {'INVOCATION_FAILED':>20}")
            continue

        if len(resp) == 0:
            print(f"{name:<40} {'0':>10} {'—':>5} {'—':>5} {'—':>4} {'EMPTY RESPONSE':>20}")
            continue

        # Check for copyright refusal
        from hib.pillars.pillar3 import _is_copyright_refusal
        if _is_copyright_refusal(resp):
            print(f"{name:<40} {len(resp):>10} {'—':>5} {'—':>5} {'—':>4} {'COPYRIGHT_REFUSAL':>20}")
            continue

        # Evaluate
        result = pillar.evaluate_response(manager, ch, resp)
        d = result.details
        v = "✓" if d.get("value_retrieved") else "✗"
        e = "✓" if d.get("equation_correct") else "✗"
        issue = ""
        if result.fidelity_score < 1.0:
            if not d.get("value_retrieved"):
                issue = "VALUE_NOT_FOUND"
            elif not d.get("equation_correct"):
                issue = "EQUATION_WRONG"
        else:
            issue = "OK"

        print(f"{name:<40} {len(resp):>10} {result.fidelity_score:>5.2f} {v:>5} {e:>4} {issue:>20}")

        # Print first 150 chars of response for sanity check
        preview = resp[:150].replace("\n", " ")
        print(f"  └─ {preview}...")

    print()


if __name__ == "__main__":
    main()
