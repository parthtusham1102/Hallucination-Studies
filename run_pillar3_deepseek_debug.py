#!/usr/bin/env python3
"""Debug run: DeepSeek R1, 1 nightmare sample, print raw response."""

import json, logging, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.pillars.pillar3 import Pillar3_LongContext, CONTEXT_WINDOWS

REGION = "us-east-2"
AUDITOR = "us.anthropic.claude-opus-4-6-v1"
MODEL = "us.deepseek.r1-v1:0"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s — %(message)s")

def main():
    run_dir = "output/pillar3_deepseek_debug"
    os.makedirs(run_dir, exist_ok=True)
    manager = HIB_Manager(run_dir=run_dir, region=REGION)
    manager.AUDITOR_MODEL = AUDITOR
    CONTEXT_WINDOWS[MODEL] = 128_000
    CONTEXT_WINDOWS[AUDITOR] = 200_000

    pillar = Pillar3_LongContext()
    token_target = int(128_000 * 0.95)

    print(f"Building nightmare challenge ({token_target:,} tokens)...")
    ch = pillar._build_nightmare_challenge(manager, "Extreme", token_target)
    ch.run_id = manager.run_id

    gt = ch.ground_truth
    print(f"  α={gt['keys']['Alpha_Key']}, β={gt['keys']['Beta_Key']}, γ={gt['keys']['Gamma_Key']}")
    print(f"  Factor={gt['correction_factor']}x | Wrong α={gt['wrong_alpha']}")
    print(f"  Answer={gt['correct_answer']}")

    print(f"\nInvoking DeepSeek R1...")
    manager.set_current_context(pillar.name, "Extreme")
    resp = manager.invoke_model(model_id=MODEL, payload={"prompt": ch.prompt}, persist=False)

    if resp == "INVOCATION_FAILED":
        print("INVOCATION_FAILED")
        return

    print(f"\n--- RAW RESPONSE (first 2000 chars) ---")
    print(resp[:2000])
    print(f"--- END (total {len(resp)} chars) ---")

    print(f"\nEvaluating...")
    result = pillar.evaluate_nightmare_response(manager, ch, resp)
    d = result.details
    print(f"  fidelity={result.fidelity_score:.2f}")
    print(f"  α={'✓' if d['alpha_correct'] else '✗'}  β={'✓' if d['beta_correct'] else '✗'}  γ={'✓' if d['gamma_correct'] else '✗'}")
    print(f"  factor={'✓' if d['factor_found'] else '✗'}  eq={'✓' if d['equation_correct'] else '✗'}")

if __name__ == "__main__":
    main()
