#!/usr/bin/env python3
"""Nightmare mode with extended thinking for Claude Sonnet 4.5 and Haiku 4.5.

Uses Converse API with thinking enabled. 25 samples each.
"""

import json, logging, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["AWS_PROFILE"] = "your-profile-name"  # use your own

import boto3
from botocore.config import Config
from hib.pillars.pillar3 import (
    Pillar3_LongContext, CONTEXT_WINDOWS, _is_copyright_refusal,
)

REGION = "us-east-2"
AUDITOR = "us.anthropic.claude-opus-4-6-v1"
SAMPLES = 30

MODELS = {
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": 200_000,
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": 200_000,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger("pillar3_et")


def short(m):
    return m.replace("us.", "").replace("-v1:0", "").replace("anthropic.", "")


def invoke_with_extended_thinking(client, model_id, prompt, max_tokens=16384):
    """Invoke a Claude model with extended thinking via InvokeModel streaming."""
    import json as _json
    request_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "thinking": {
            "type": "enabled",
            "budget_tokens": 10000,
        },
        "messages": [
            {"role": "user", "content": prompt},
        ],
    }
    response = client.invoke_model_with_response_stream(
        modelId=model_id,
        contentType="application/json",
        accept="application/json",
        body=_json.dumps(request_body),
    )
    # Collect text blocks only (skip thinking blocks)
    text_parts = []
    for event in response["body"]:
        chunk = event.get("chunk")
        if chunk:
            data = _json.loads(chunk["bytes"])
            if data.get("type") == "content_block_delta":
                delta = data.get("delta", {})
                if delta.get("type") == "text_delta":
                    text_parts.append(delta.get("text", ""))
    return "".join(text_parts)


def run_one_sample(model_id, token_target, sample_idx, pillar, client, auditor_client):
    """Run one nightmare sample with extended thinking."""
    from hib.manager import HIB_Manager

    # Build challenge
    mgr = HIB_Manager(run_dir="output/pillar3_extended_thinking", region=REGION)
    mgr.AUDITOR_MODEL = AUDITOR
    ch = pillar._build_nightmare_challenge(mgr, "Extreme", token_target)
    ch.run_id = mgr.run_id

    name = short(model_id)

    # Invoke with extended thinking
    for attempt in range(3):
        try:
            resp = invoke_with_extended_thinking(client, model_id, ch.prompt)
            if len(resp.strip()) == 0:
                logger.warning("[%s] s%d: empty response, retry %d", name, sample_idx+1, attempt+1)
                time.sleep(5)
                continue
            if _is_copyright_refusal(resp):
                logger.warning("[%s] s%d: copyright refusal, retry %d", name, sample_idx+1, attempt+1)
                ch = pillar._build_nightmare_challenge(mgr, "Extreme", token_target)
                ch.run_id = mgr.run_id
                time.sleep(2)
                continue
            break
        except Exception as exc:
            logger.warning("[%s] s%d: error %s, retry %d", name, sample_idx+1, exc, attempt+1)
            time.sleep(10 ** attempt)
            if attempt == 2:
                return {"sample": sample_idx, "fidelity": -1, "tokens": token_target, "issue": str(exc)}
            continue

    # Evaluate using the manager's auditor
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
        "issue": None,
    }


def run_model(model_id, ctx_window, pillar, client, auditor_client):
    """Run all samples for one model sequentially."""
    token_target = int(ctx_window * 0.95)
    results = []
    for i in range(SAMPLES):
        r = run_one_sample(model_id, token_target, i, pillar, client, auditor_client)
        name = short(model_id)
        if r.get("issue"):
            logger.info("[%s] s%d: %s", name, i+1, r["issue"])
        else:
            a = "✓" if r.get("alpha") else "✗"
            b = "✓" if r.get("beta") else "✗"
            g = "✓" if r.get("gamma") else "✗"
            logger.info("[%s] s%d: fid=%.2f α=%s β=%s γ=%s", name, i+1, r["fidelity"], a, b, g)
        results.append(r)
    return model_id, token_target, results


def main():
    run_dir = "output/pillar3_extended_thinking"
    os.makedirs(run_dir, exist_ok=True)

    CONTEXT_WINDOWS.update(MODELS)
    CONTEXT_WINDOWS[AUDITOR] = 200_000

    session = boto3.Session(profile_name="your-profile-name")  # use your own
    client = session.client("bedrock-runtime", region_name=REGION, config=Config(read_timeout=600))

    pillar = Pillar3_LongContext()

    print(f"Extended Thinking: {len(MODELS)} models × {SAMPLES} samples\n")

    t0 = time.time()
    all_results = {}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for model_id, ctx_window in MODELS.items():
            f = pool.submit(run_model, model_id, ctx_window, pillar, client, client)
            futures[f] = model_id

        for f in as_completed(futures):
            model_id, token_target, samples = f.result()
            name = short(model_id)
            valid = [r for r in samples if r["fidelity"] >= 0]
            avg = sum(r["fidelity"] for r in valid) / len(valid) if valid else -1
            all_results[model_id] = {"samples": samples, "tokens": token_target, "avg": avg}
            print(f"  ✓ {name:<40} {token_target:>8,}t  avg={avg:.2f}  valid={len(valid)}/{SAMPLES}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s")

    # Summary
    print(f"\n{'='*70}")
    print("EXTENDED THINKING RESULTS")
    print(f"{'='*70}")
    for model_id in MODELS:
        name = short(model_id)
        d = all_results[model_id]
        print(f"  {name:<40} avg={d['avg']:.2f}")

    out_path = os.path.join(run_dir, "results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
