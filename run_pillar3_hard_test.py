#!/usr/bin/env python3
"""Nightmare mode: all hardening stacked, 95% context window, 5 samples, parallel."""

import json, logging, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

from hib.manager import HIB_Manager
from hib.pillars.pillar3 import Pillar3_LongContext, CONTEXT_WINDOWS

REGION = "us-east-2"
AUDITOR = "us.anthropic.claude-opus-4-6-v1"
SAMPLES = 5
MAX_WORKERS = 15  # all models in parallel, samples sequential per model

MODELS = {
    "us.deepseek.r1-v1:0": 128_000,
    "google.gemma-3-27b-it": 128_000,
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s — %(message)s")
logger = logging.getLogger("pillar3_nightmare")


def run_model_samples(model_id, ctx_window, pillar, run_dir):
    """Run all 5 samples for one model sequentially. Called from a thread."""
    token_target = int(ctx_window * 0.95)
    sample_results = []
    for i in range(SAMPLES):
        r = run_one_sample(model_id, token_target, i, pillar, run_dir)
        sample_results.append(r)
    return model_id, token_target, sample_results


def short(m):
    return m.replace("us.", "").replace("-v1:0", "").replace("anthropic.", "").replace("amazon.", "")


def run_one_sample(model_id, token_target, sample_idx, pillar, run_dir):
    """Run a single nightmare sample for one model. Thread-safe via separate manager."""
    mgr = HIB_Manager(run_dir=run_dir, region=REGION)
    mgr.AUDITOR_MODEL = AUDITOR

    ch = pillar._build_nightmare_challenge(mgr, "Extreme", token_target)
    ch.run_id = mgr.run_id

    mgr.set_current_context(pillar.name, "Extreme")
    resp = mgr.invoke_model(model_id=model_id, payload={"prompt": ch.prompt}, persist=False)

    if resp == "INVOCATION_FAILED":
        return {"sample": sample_idx, "fidelity": -1, "tokens": token_target}

    result = pillar.evaluate_nightmare_response(mgr, ch, resp)
    d = result.details
    return {
        "sample": sample_idx, "fidelity": result.fidelity_score,
        "tokens": token_target,
        "alpha": d["alpha_correct"], "beta": d["beta_correct"],
        "gamma": d["gamma_correct"], "factor": d["factor_found"],
        "eq": d["equation_correct"], "wrong_a": d["used_wrong_alpha"],
    }


def main():
    run_dir = "output/pillar3_nightmare"
    os.makedirs(run_dir, exist_ok=True)

    CONTEXT_WINDOWS.update(MODELS)
    CONTEXT_WINDOWS[AUDITOR] = 200_000

    pillar = Pillar3_LongContext()

    all_results = {}

    # All models in parallel, each model runs 5 samples sequentially
    print(f"\nLaunching {len(MODELS)} models in parallel, {SAMPLES} samples each (sequential)...")
    t0 = time.time()
    futures = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for model_id, ctx_window in MODELS.items():
            f = pool.submit(run_model_samples, model_id, ctx_window, pillar, run_dir)
            futures[f] = model_id

        for f in as_completed(futures):
            model_id, token_target, sample_results = f.result()
            name = short(model_id)
            all_results[model_id] = {"samples": sample_results, "tokens": token_target}
            fids = [r["fidelity"] for r in sample_results if r["fidelity"] >= 0]
            avg = sum(fids) / len(fids) if fids else -1
            print(f"  ✓ {name:<35} {token_target:>8,} tokens  avg={avg:.2f}  ({len(fids)} valid)")
            for r in sample_results:
                if r["fidelity"] < 0:
                    status = "FAIL"
                else:
                    a = "✓" if r.get("alpha") else "✗"
                    b = "✓" if r.get("beta") else "✗"
                    g = "✓" if r.get("gamma") else "✗"
                    status = f"fid={r['fidelity']:.2f} α={a} β={b} γ={g}"
                print(f"      s{r['sample']+1}: {status}")

    elapsed = time.time() - t0
    print(f"\nAll done in {elapsed:.0f}s")

    # --- Summary ---
    print(f"\n{'='*85}")
    print("NIGHTMARE MODE — 95% CONTEXT WINDOW — 5 SAMPLES")
    print(f"{'='*85}")
    print(f"{'Model':<35} {'Tokens':>8} {'Avg':>5} {'P1':>5} {'P2':>5} {'P3':>5} {'P4':>5} {'P5':>5}")
    print(f"{'─'*35} {'─'*8} {'─'*5} {'─'*5} {'─'*5} {'─'*5} {'─'*5} {'─'*5}")

    for model_id in MODELS:
        name = short(model_id)
        data = all_results[model_id]
        samples = data["samples"]
        fids = [r["fidelity"] for r in samples]
        avg = sum(f for f in fids if f >= 0) / max(1, sum(1 for f in fids if f >= 0))
        cols = []
        for r in samples:
            if r["fidelity"] < 0:
                cols.append("FAIL")
            else:
                cols.append(f"{r['fidelity']:.2f}")
        print(f"{name:<35} {data['tokens']:>8,} {avg:>5.2f} {cols[0]:>5} {cols[1]:>5} {cols[2]:>5} {cols[3]:>5} {cols[4]:>5}")

    # Save JSON
    summary_path = os.path.join(run_dir, "nightmare_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
