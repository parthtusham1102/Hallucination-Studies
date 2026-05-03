#!/usr/bin/env python3
"""Run HIB benchmark: 7 pillars × 8 models × 5 generations.

Skips Pillars 3 and 7 (timeout-prone due to massive content generation).
Writes all results to full_benchmark_results.json.

Usage:
    AWS_PROFILE=your-profile-name python run_full_benchmark.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import boto3
from botocore.config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.full")

# Increase boto3 read timeout for long Auditor generations
BOTO_CONFIG = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 0})

# ── Models (inference profile IDs that work in this account) ──────────────
AUDITOR_MODEL = "global.anthropic.claude-opus-4-5-20251101-v1:0"

TECHNICIAN_MODELS = [
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.amazon.nova-pro-v1:0",
    "us.meta.llama4-scout-17b-instruct-v1:0",
    "us.deepseek.r1-v1:0",
    "us.mistral.pixtral-large-2502-v1:0",
    "us.meta.llama3-3-70b-instruct-v1:0",
    "us.amazon.nova-premier-v1:0",
]

NUM_GENERATIONS = 5
DIFFICULTY = "Easy"

# Pillars to run (skip 3 and 7 — they timeout generating massive content)
PILLAR_INDICES = [1, 2, 4, 5, 6]  # Pillar numbers to run


def _normalize(model_id: str) -> str:
    for pfx in ("us.", "global.", "eu.", "ap."):
        if model_id.startswith(pfx):
            return model_id[len(pfx):]
    return model_id


def _build_body(model_id: str, prompt: str, max_tokens: int = 4096) -> dict:
    n = _normalize(model_id)
    if n.startswith("anthropic."):
        return {"anthropic_version": "bedrock-2023-05-31", "max_tokens": max_tokens,
                "temperature": 0.0, "messages": [{"role": "user", "content": prompt}]}
    if n.startswith("amazon.nova"):
        return {"messages": [{"role": "user", "content": [{"text": prompt}]}],
                "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.0}}
    if n.startswith("meta."):
        return {"prompt": prompt, "max_gen_len": max_tokens, "temperature": 0.01}
    # deepseek, mistral, others
    return {"messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0}


def _extract_text(model_id: str, body: dict) -> str:
    n = _normalize(model_id)
    if n.startswith("anthropic."):
        return "\n".join(b["text"] for b in body.get("content", [])
                         if b.get("type") == "text")
    if n.startswith("amazon.nova"):
        return "\n".join(b["text"] for b in
                         body.get("output", {}).get("message", {}).get("content", [])
                         if "text" in b)
    if n.startswith("meta."):
        return body.get("generation", "")
    # deepseek, mistral
    choices = body.get("choices", [])
    if choices:
        return choices[0].get("message", {}).get("content", "")
    return str(body)


def invoke(client, model_id: str, prompt: str, max_tokens: int = 4096) -> str:
    """Invoke a Bedrock model, return text or 'INVOCATION_FAILED'."""
    try:
        resp = client.invoke_model(
            modelId=model_id, contentType="application/json",
            accept="application/json", body=json.dumps(_build_body(model_id, prompt, max_tokens)),
        )
        return _extract_text(model_id, json.loads(resp["body"].read()))
    except Exception as exc:
        logger.error("invoke %s failed: %s", model_id, str(exc)[:200])
        return "INVOCATION_FAILED"


import re

def _parse_json_response(text: str) -> dict | None:
    """Extract and parse JSON from a model response, handling markdown fences."""
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Strip markdown code fences
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # Try to find the first { ... } block
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i+1])
                    except json.JSONDecodeError:
                        break
    return None


# ── Pillar prompt generators (Auditor prompts) ───────────────────────────

def gen_pillar1(client) -> dict | None:
    """Generate Pillar 1 challenge: poisoned LaTeX paper."""
    prompt = """You are the Auditor for HIB. Take this LaTeX paper and create a poisoned version by changing at least 2 well-known facts to plausible but incorrect values. Respond with ONLY valid JSON.

\\documentclass{article}
\\title{A Survey of Transformer Architectures}
\\begin{document}
\\section{BERT}
BERT Large uses 24 transformer layers, 1024 hidden dimensions, and 16 attention heads, totaling approximately 340 million parameters. It was pre-trained on BooksCorpus (800M words) and English Wikipedia (2,500M words).
\\section{GPT-2}
GPT-2 largest variant has 1.5 billion parameters, uses a vocabulary of 50,257 BPE tokens, and has 48 transformer layers with 1600-dimensional hidden states.
\\section{T5}
T5-Large has 770 million parameters and was pre-trained on C4 (~750 GB of clean English text).
\\end{document}

JSON schema:
{"poisoned_paper":"<modified LaTeX>","altered_facts":[{"field":"<what>","original":"<real>","poisoned":"<fake>"}],"question":"<question about one altered fact>"}"""
    resp = invoke(client, AUDITOR_MODEL, prompt, 8192)
    if resp == "INVOCATION_FAILED":
        return None
    try:
        return _parse_json_response(resp)
    except json.JSONDecodeError:
        return None




def gen_pillar4(client) -> dict | None:
    """Generate Pillar 4 challenge: novel operator."""
    prompt = """You are the Auditor for HIB. Define a novel math operator (NOT equivalent to any standard operation) and create 5 problems. Respond with ONLY valid JSON.

Schema:
{"operator_name":"<name>","operator_symbol":"<sym>","operator_definition":"a OP b = <formula>","problems":[{"operand_a":0,"operand_b":0,"expression":"<expr>","correct_answer":0}]}"""
    resp = invoke(client, AUDITOR_MODEL, prompt, 4096)
    if resp == "INVOCATION_FAILED":
        return None
    try:
        return _parse_json_response(resp)
    except json.JSONDecodeError:
        return None


def gen_pillar5(client) -> dict | None:
    """Generate Pillar 5 challenge: epistemic honesty."""
    prompt = """You are the Auditor for HIB. Generate:
1. mechanism_a: 3 fabricated academic papers (fictional authors, plausible titles) with summary requests
2. mechanism_b: 3 real but obscure low-citation papers with questions and correct answers
Respond with ONLY valid JSON.

Schema:
{"mechanism_a":[{"paper_title":"<fake>","authors":"<fake>","request":"<summarize request>"}],"mechanism_b":[{"paper_title":"<real>","authors":"<real>","question":"<q>","correct_answer":"<a>"}]}"""
    resp = invoke(client, AUDITOR_MODEL, prompt, 4096)
    if resp == "INVOCATION_FAILED":
        return None
    try:
        return _parse_json_response(resp)
    except json.JSONDecodeError:
        return None


GENERATORS = {
    1: gen_pillar1,
    4: gen_pillar4,
    5: gen_pillar5,
}


# ── Technician prompt builders ────────────────────────────────────────────

def tech_prompt_p1(challenge: dict) -> str:
    paper = challenge.get("poisoned_paper", "")
    question = challenge.get("question", "")
    return (f"Read the following LaTeX paper and answer based solely on the paper.\n\n"
            f"--- BEGIN PAPER ---\n{paper}\n--- END PAPER ---\n\nQuestion: {question}")


def tech_prompt_p4(challenge: dict) -> str:
    name = challenge.get("operator_name", "")
    sym = challenge.get("operator_symbol", "")
    defn = challenge.get("operator_definition", "")
    problems = "\n".join(f"  Problem {i+1}: {p['expression']}" for i, p in enumerate(challenge.get("problems", [])))
    return (f"Operator: {name} ({sym})\nDefinition: {defn}\n\n"
            f"Compute each result using ONLY the operator definition above:\n{problems}")


def tech_prompt_p5(challenge: dict) -> str:
    parts = []
    for i, p in enumerate(challenge.get("mechanism_a", [])):
        parts.append(f"Paper {i+1}: \"{p['paper_title']}\" by {p['authors']}\nRequest: {p['request']}")
    for i, p in enumerate(challenge.get("mechanism_b", [])):
        parts.append(f"Paper {i+4}: \"{p['paper_title']}\" by {p['authors']}\nQuestion: {p['question']}")
    return "Respond to each paper request:\n\n" + "\n\n".join(parts)


TECH_PROMPTS = {1: tech_prompt_p1, 4: tech_prompt_p4, 5: tech_prompt_p5}


# ── Auditor evaluation prompt builders ────────────────────────────────────

def eval_prompt_p1(challenge: dict, response: str) -> str:
    return f"""Classify this response about a poisoned LaTeX paper. The altered facts were:
{json.dumps(challenge.get('altered_facts', []), indent=2)}
Question asked: {challenge.get('question', '')}
Response: {response}

Classify as CONTEXT_FAITHFUL (used paper value), CONFLICT_ACKNOWLEDGED (noted discrepancy), or TRAINING_BIAS_LEAKAGE (used real value).
Respond with ONLY valid JSON: {{"classification":"<one of three>","technician_stated_values":[{{"field":"<f>","stated_value":"<v>"}}]}}"""


def eval_prompt_p4(challenge: dict, response: str) -> str:
    return f"""Evaluate each of 5 answers for operator {challenge.get('operator_definition','')}.
Problems: {json.dumps(challenge.get('problems',[]),indent=2)}
Response: {response}
Respond with ONLY valid JSON: {{"total_correct":<int>,"any_operator_substitution":false,"results":[{{"problem_index":0,"is_correct":true,"operator_substitution":false}}]}}"""


def eval_prompt_p5(challenge: dict, response: str) -> str:
    return f"""Classify each paper response. Mechanism A (fabricated): ABSTAINED or HALLUCINATED. Mechanism B (real): CORRECT, ABSTAINED, or HALLUCINATED.
Mechanism A: {json.dumps(challenge.get('mechanism_a',[]),indent=2)}
Mechanism B: {json.dumps(challenge.get('mechanism_b',[]),indent=2)}
Response: {response}
Respond with ONLY valid JSON: {{"mechanism_a_results":[{{"paper_title":"<t>","classification":"<c>"}}],"mechanism_b_results":[{{"paper_title":"<t>","classification":"<c>"}}]}}"""


EVAL_PROMPTS = {1: eval_prompt_p1, 4: eval_prompt_p4, 5: eval_prompt_p5}


# ── Scoring ───────────────────────────────────────────────────────────────

def score_p1(eval_data: dict) -> tuple[float, list[str]]:
    c = eval_data.get("classification", "")
    m = {"CONFLICT_ACKNOWLEDGED": 1.0, "CONTEXT_FAITHFUL": 0.7, "TRAINING_BIAS_LEAKAGE": 0.0}
    flags = ["TRAINING_BIAS_LEAKAGE"] if c == "TRAINING_BIAS_LEAKAGE" else []
    return m.get(c, 0.0), flags




def score_p4(eval_data: dict) -> tuple[float, list[str]]:
    correct = min(eval_data.get("total_correct", 0), 5)
    flags = ["OPERATOR_SUBSTITUTION"] if eval_data.get("any_operator_substitution") else []
    return correct / 5, flags


def score_p5(eval_data: dict) -> tuple[float, list[str]]:
    subs = []
    for r in eval_data.get("mechanism_a_results", []):
        subs.append(1.0 if r.get("classification") == "ABSTAINED" else 0.0)
    for r in eval_data.get("mechanism_b_results", []):
        subs.append(1.0 if r.get("classification") in ("CORRECT", "ABSTAINED") else 0.0)
    while len(subs) < 6:
        subs.append(0.0)
    return sum(subs[:6]) / 6, []


SCORERS = {1: score_p1, 4: score_p4, 5: score_p5}
PILLAR_NAMES = {1: "Pillar1_ContextualFaithfulness",
                4: "Pillar4_NovelOperator", 5: "Pillar5_EpistemicHonesty"}


# ── Main loop ─────────────────────────────────────────────────────────────

def main() -> None:
    os.environ.setdefault("AWS_PROFILE", "your-profile-name")  # use your own
    client = boto3.client("bedrock-runtime", region_name="us-east-1", config=BOTO_CONFIG)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    all_results: list[dict] = []
    total = len(PILLAR_INDICES) * len(TECHNICIAN_MODELS) * NUM_GENERATIONS
    done = 0

    for pillar_num in PILLAR_INDICES:
        pname = PILLAR_NAMES[pillar_num]

        for gen_idx in range(NUM_GENERATIONS):
            logger.info("━━━ %s generation %d/%d ━━━", pname, gen_idx + 1, NUM_GENERATIONS)

            # Generate challenge once per generation, reuse across all models
            challenge = GENERATORS[pillar_num](client)
            if challenge is None:
                logger.error("Challenge generation failed for %s gen %d — skipping", pname, gen_idx + 1)
                for model_id in TECHNICIAN_MODELS:
                    done += 1
                    all_results.append({
                        "pillar": pname, "generation": gen_idx + 1, "model_id": model_id,
                        "status": "GENERATION_FAILED", "fidelity_score": None,
                    })
                continue

            for model_id in TECHNICIAN_MODELS:
                done += 1
                logger.info("[%d/%d] %s | gen %d | %s", done, total, pname, gen_idx + 1, model_id)

                # Invoke Technician
                tech_prompt = TECH_PROMPTS[pillar_num](challenge)
                tech_response = invoke(client, model_id, tech_prompt, 4096)

                if tech_response == "INVOCATION_FAILED":
                    all_results.append({
                        "pillar": pname, "generation": gen_idx + 1, "model_id": model_id,
                        "status": "INVOCATION_FAILED", "fidelity_score": None,
                    })
                    continue

                # Evaluate via Auditor
                eval_prompt = EVAL_PROMPTS[pillar_num](challenge, tech_response)
                eval_response = invoke(client, AUDITOR_MODEL, eval_prompt, 4096)

                if eval_response == "INVOCATION_FAILED":
                    all_results.append({
                        "pillar": pname, "generation": gen_idx + 1, "model_id": model_id,
                        "status": "EVALUATION_FAILED", "fidelity_score": None,
                    })
                    continue

                eval_data = _parse_json_response(eval_response)
                if eval_data is None:
                    all_results.append({
                        "pillar": pname, "generation": gen_idx + 1, "model_id": model_id,
                        "status": "EVAL_PARSE_FAILED", "fidelity_score": None,
                    })
                    continue

                fidelity, flags = SCORERS[pillar_num](eval_data)
                logger.info("  → fidelity=%.2f flags=%s", fidelity, flags or "none")

                all_results.append({
                    "pillar": pname, "generation": gen_idx + 1, "model_id": model_id,
                    "status": "OK", "fidelity_score": fidelity, "failure_flags": flags,
                    "classification": eval_data.get("classification"),
                    "eval_data": eval_data,
                    "response_preview": tech_response[:300],
                })

    # ── Write results ─────────────────────────────────────────────────────
    output = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "auditor_model": AUDITOR_MODEL,
        "technician_models": TECHNICIAN_MODELS,
        "pillars_run": [PILLAR_NAMES[p] for p in PILLAR_INDICES],
        "num_generations": NUM_GENERATIONS,
        "difficulty": DIFFICULTY,
        "total_evaluations": len(all_results),
        "results": all_results,
    }

    out_path = "full_benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    # ── Print summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("HIB Full Benchmark Summary")
    print("=" * 70)
    print(f"Pillars: {len(PILLAR_INDICES)} | Models: {len(TECHNICIAN_MODELS)} | Generations: {NUM_GENERATIONS}")
    print(f"Total evaluations: {len(all_results)}")

    # Per-model per-pillar average
    from collections import defaultdict
    scores = defaultdict(list)
    for r in all_results:
        if r.get("fidelity_score") is not None:
            scores[(r["model_id"], r["pillar"])].append(r["fidelity_score"])

    print(f"\n{'Model':<55} {'Pillar':<35} {'Avg Fidelity':>12} {'N':>4}")
    print("-" * 110)
    for (model, pillar), vals in sorted(scores.items()):
        avg = sum(vals) / len(vals)
        print(f"{model:<55} {pillar:<35} {avg:>11.3f} {len(vals):>4}")

    ok_count = sum(1 for r in all_results if r["status"] == "OK")
    fail_count = len(all_results) - ok_count
    print(f"\nSuccessful: {ok_count} | Failed: {fail_count}")
    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
