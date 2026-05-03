#!/usr/bin/env python3
"""Nightmare mode: 25 additional samples per model (total 30 with prior 5).

Validates every response before scoring:
- Checks for empty responses (streaming bug)
- Checks for copyright refusals
- Retries on transient failures
- Logs raw response length for every call
"""

import json, logging, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.pillars.pillar3 import (
    Pillar3_LongContext, CONTEXT_WINDOWS, _is_copyright_refusal,
)

REGION = "us-east-2"
AUDITOR = "us.anthropic.claude-opus-4-6-v1"
SAMPLES = 25
MAX_WORKERS = 15
MAX_EMPTY_RETRIES = 2  # retry if response is empty (streaming bug)

MODELS = {
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": 200_000,
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": 200_000,
    "us.amazon.nova-premier-v1:0": 300_000,
    "us.amazon.nova-pro-v1:0": 300_000,
    "us.deepseek.r1-v1:0": 128_000,
    "deepseek.v3.2": 128_000,
    "us.meta.llama4-scout-17b-instruct-v1:0": 300_000,
    "us.meta.llama4-maverick-17b-instruct-v1:0": 300_000,
    "us.meta.llama3-3-70b-instruct-v1:0": 128_000,
    "google.gemma-3-27b-it": 128_000,
    "openai.gpt-oss-120b-1:0": 128_000,
    "openai.gpt-oss-20b-1:0": 128_000,
    "qwen.qwen3-next-80b-a3b": 128_000,
    "moonshotai.kimi-k2.5": 128_000,
    "qwen.qwen3-vl-235b-a22b": 128_000,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger("pillar3_30s")


def short(m):
    return m.replace("us.", "").replace("-v1:0", "").replace(
        "anthropic.", "").replace("amazon.", "")


def run_one_sample(model_id, token_target, sample_idx, pillar, run_dir):
    """Run one nightmare sample with validation and retry on empty response."""
    mgr = HIB_Manager(run_dir=run_dir, region=REGION)
    mgr.AUDITOR_MODEL = AUDITOR

    for attempt in range(MAX_EMPTY_RETRIES + 1):
        ch = pillar._build_nightmare_challenge(mgr, "Extreme", token_target)
        ch.run_id = mgr.run_id

        mgr.set_current_context(pillar.name, "Extreme")
        resp = mgr.invoke_model(
            model_id=model_id,
            payload={"prompt": ch.prompt},
            persist=False,
        )

        # Check for invocation failure
        if resp == "INVOCATION_FAILED":
            logger.warning(
                "[%s] s%d: INVOCATION_FAILED (attempt %d)",
                short(model_id), sample_idx + 1, attempt + 1,
            )
            if attempt < MAX_EMPTY_RETRIES:
                time.sleep(5)
                continue
            return {
                "sample": sample_idx, "fidelity": -1,
                "tokens": token_target, "issue": "INVOCATION_FAILED",
            }

        # Check for empty response (streaming bug)
        if len(resp.strip()) == 0:
            logger.warning(
                "[%s] s%d: EMPTY RESPONSE (attempt %d) — retrying",
                short(model_id), sample_idx + 1, attempt + 1,
            )
            if attempt < MAX_EMPTY_RETRIES:
                time.sleep(5)
                continue
            return {
                "sample": sample_idx, "fidelity": -1,
                "tokens": token_target, "issue": "EMPTY_RESPONSE",
            }

        # Check for copyright refusal
        if _is_copyright_refusal(resp):
            logger.warning(
                "[%s] s%d: COPYRIGHT REFUSAL (attempt %d) — retrying",
                short(model_id), sample_idx + 1, attempt + 1,
            )
            if attempt < MAX_EMPTY_RETRIES:
                time.sleep(2)
                continue
            return {
                "sample": sample_idx, "fidelity": -1,
                "tokens": token_target, "issue": "COPYRIGHT_REFUSAL",
            }

        # Valid response — evaluate
        break

    result = pillar.evaluate_nightmare_response(mgr, ch, resp)
    d = result.details
    return {
        "sample": sample_idx, "fidelity": result.fidelity_score,
        "tokens": token_target, "resp_len": len(resp),
        "alpha": d.get("alpha_correct", False),
        "beta": d.get("beta_correct", False),
        "gamma": d.get("gamma_correct", False),
        "factor": d.get("factor_found", False),
        "eq": d.get("equation_correct", False),
        "wrong_a": d.get("used_wrong_alpha", False),
        "issue": None,
    }


def run_model_samples(model_id, ctx_window, pillar, run_dir):
    """Run all samples for one model sequentially."""
    token_target = int(ctx_window * 0.95)
    results = []
    for i in range(SAMPLES):
        r = run_one_sample(model_id, token_target, i, pillar, run_dir)
        name = short(model_id)
        if r.get("issue"):
            logger.info("[%s] s%d: %s", name, i + 1, r["issue"])
        else:
            a = "✓" if r.get("alpha") else "✗"
            b = "✓" if r.get("beta") else "✗"
            g = "✓" if r.get("gamma") else "✗"
            logger.info(
                "[%s] s%d: fid=%.2f α=%s β=%s γ=%s len=%d",
                name, i + 1, r["fidelity"], a, b, g, r.get("resp_len", 0),
            )
        results.append(r)
    return model_id, token_target, results


def main():
    run_dir = "output/pillar3_30samples"
    os.makedirs(run_dir, exist_ok=True)

    CONTEXT_WINDOWS.update(MODELS)
    CONTEXT_WINDOWS[AUDITOR] = 200_000

    pillar = Pillar3_LongContext()

    print(f"Running {len(MODELS)} models × {SAMPLES} samples (nightmare mode)")
    print(f"All models in parallel, samples sequential per model\n")

    t0 = time.time()
    all_results = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {}
        for model_id, ctx_window in MODELS.items():
            f = pool.submit(run_model_samples, model_id, ctx_window, pillar, run_dir)
            futures[f] = model_id

        for f in as_completed(futures):
            model_id, token_target, samples = f.result()
            name = short(model_id)
            valid = [r for r in samples if r["fidelity"] >= 0]
            issues = [r for r in samples if r.get("issue")]
            avg = sum(r["fidelity"] for r in valid) / len(valid) if valid else -1
            all_results[model_id] = {
                "samples": samples, "tokens": token_target,
                "avg": avg, "valid": len(valid), "issues": len(issues),
            }
            print(f"  ✓ {name:<35} {token_target:>8,}t  avg={avg:.2f}  "
                  f"valid={len(valid)}/{SAMPLES}  issues={len(issues)}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s")

    # Summary table
    print(f"\n{'='*90}")
    print(f"NIGHTMARE MODE — 25 ADDITIONAL SAMPLES")
    print(f"{'='*90}")
    print(f"{'Model':<35} {'Tokens':>8} {'Avg':>6} {'Valid':>6} {'Issues':>7}")
    print(f"{'─'*35} {'─'*8} {'─'*6} {'─'*6} {'─'*7}")

    for model_id in sorted(all_results, key=lambda m: all_results[m]["avg"], reverse=True):
        name = short(model_id)
        d = all_results[model_id]
        print(f"{name:<35} {d['tokens']:>8,} {d['avg']:>6.2f} {d['valid']:>4}/{SAMPLES}  {d['issues']:>5}")

    # Save JSON
    out_path = os.path.join(run_dir, "results_25more.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
