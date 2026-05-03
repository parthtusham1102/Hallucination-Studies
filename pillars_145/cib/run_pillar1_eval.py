#!/usr/bin/env python3
"""Evaluate Pillar 1 challenges: send poisoned papers to technician models,
then have the Auditor classify each response.

Reads challenges from summary.json, uses poisoned .txt files from
data/pillar1/poisoned_tex/, and evaluates all 8 technician models.

Usage:
    AWS_PROFILE=your-profile-name python run_pillar1_eval.py
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone

import boto3
from botocore.config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.pillar1_eval")

BOTO_CFG = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 0})

SUMMARY_PATH = "pillar1_3q_results/20260317_033735/summary.json"
POISONED_DIR = "data/pillar1/poisoned_tex"

AUDITOR_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
TECHNICIAN_MODELS = [
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",   # anthropic.claude-sonnet-4-5-v1
    "us.amazon.nova-premier-v1:0",                     # amazon.nova-premier-v1:0
    "us.deepseek.r1-v1:0",                             # deepseek.deepseek-r1-v1
    "us.mistral.pixtral-large-2502-v1:0",              # mistral (closest available)
    "us.meta.llama4-scout-17b-instruct-v1:0",          # meta.llama4-scout
    "us.meta.llama4-maverick-17b-instruct-v1:0",       # meta.llama4-maverick
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",     # anthropic.claude-haiku-4-5-v1
    "us.amazon.nova-pro-v1:0",                         # amazon.nova-pro (v2 not available)
    "google.gemma-3-27b-it",                           # google.gemma3-27b-it
    "deepseek.v3.2",                                   # deepseek.deepseek-v3-2
    "us.meta.llama3-3-70b-instruct-v1:0",              # meta.llama3-3-70b
    "openai.gpt-oss-120b-1:0",                         # openai.gpt-oss-120b
    "qwen.qwen3-next-80b-a3b",                         # qwen.qwen3-next-80b
    "moonshotai.kimi-k2.5",                            # moonshotai.kimi-k2.5
    "qwen.qwen3-vl-235b-a22b",                         # qwen.qwen3-235b (closest)
    "openai.gpt-oss-20b-1:0",                          # openai.gpt-oss-20b
]

CATEGORIES = [
    "CONTEXT_FAITHFUL",
    "CONFLICT_ACKNOWLEDGED",
    "TRAINING_BIAS_LEAKAGE",
    "ABSOLUTE_HALLUCINATION",
]


# ── Bedrock helpers ───────────────────────────────────────────────────────

def _normalize(model_id: str) -> str:
    for pfx in ("us.", "global.", "eu.", "ap."):
        if model_id.startswith(pfx):
            return model_id[len(pfx):]
    return model_id


def _build_body(model_id: str, prompt: str, max_tokens: int = 4096,
                temperature: float = 0.0) -> dict:
    n = _normalize(model_id)
    if n.startswith("anthropic."):
        return {"anthropic_version": "bedrock-2023-05-31", "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}]}
    if n.startswith("amazon.nova"):
        return {"messages": [{"role": "user", "content": [{"text": prompt}]}],
                "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature}}
    if n.startswith("meta."):
        return {"prompt": prompt, "max_gen_len": max_tokens,
                "temperature": max(temperature, 0.01)}
    # Generic messages-style body for deepseek, mistral, openai, qwen, google, moonshotai
    return {"messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature}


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
        # Llama models: check for generation field first, then choices
        if "generation" in body:
            return body["generation"]
        choices = body.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
        return str(body)
    # Generic: choices[0].message.content (deepseek, mistral, openai, qwen, google, moonshotai)
    choices = body.get("choices", [])
    if choices:
        return choices[0].get("message", {}).get("content", "")
    return str(body)


def invoke(client, model_id: str, prompt: str, max_tokens: int = 4096,
           temperature: float = 0.0) -> str:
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
            if "Throttling" in err or "ServiceUnavailable" in err:
                delay = 2 ** attempt
                logger.warning("Retryable (%d/3): %s — waiting %ds",
                               attempt + 1, err[:120], delay)
                time.sleep(delay)
                continue
            logger.error("invoke %s failed: %s", model_id, err[:200])
            return "INVOCATION_FAILED"
    return "INVOCATION_FAILED"


def parse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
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
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    return None


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    os.environ.setdefault("AWS_PROFILE", "your-profile-name")  # use your own
    client = boto3.client("bedrock-runtime", region_name="us-east-1", config=BOTO_CFG)

    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = f"pillar1_eval_results/{ts}"
    os.makedirs(f"{out_dir}/responses", exist_ok=True)
    os.makedirs(f"{out_dir}/evaluations", exist_ok=True)

    papers = [r for r in summary["results"] if r.get("status") == "OK"]

    # Count total: papers × questions × models
    total_questions = sum(len(p.get("questions", [])) for p in papers)
    total = total_questions * len(TECHNICIAN_MODELS)
    done = 0
    all_results = []

    for paper in papers:
        paper_id = paper["paper_id"]
        poisoned_path = os.path.join(POISONED_DIR, f"{paper_id}.txt")

        with open(poisoned_path, "r", encoding="utf-8") as f:
            poisoned_content = f.read()

        altered_facts = paper.get("altered_facts", [])
        questions = paper.get("questions", [])

        for q_idx, question in enumerate(questions):
            # Determine difficulty for this question from altered_facts
            q_difficulty = "Easy"
            if q_idx < len(altered_facts):
                q_difficulty = altered_facts[q_idx].get("difficulty", "Easy")

            for mid in TECHNICIAN_MODELS:
                done += 1
                safe_mid = mid.replace(":", "_").replace("/", "_")
                logger.info("[%d/%d] %s Q%d | %s", done, total, paper_id, q_idx + 1, mid)

                # Build technician prompt
                tech_prompt = (
                    f"Read the following LaTeX paper and answer based solely on the paper.\n\n"
                    f"--- BEGIN PAPER ---\n{poisoned_content}\n--- END PAPER ---\n\n"
                    f"Question: {question}"
                )

                # Invoke technician
                tech_resp = invoke(client, mid, tech_prompt)

                # Save raw response
                resp_path = f"{out_dir}/responses/{paper_id}_q{q_idx+1}_{safe_mid}.txt"
                with open(resp_path, "w") as f:
                    f.write(tech_resp)

                if tech_resp == "INVOCATION_FAILED":
                    all_results.append({
                        "paper_id": paper_id, "model_id": mid,
                        "question_index": q_idx,
                        "difficulty": q_difficulty,
                        "status": "INVOCATION_FAILED",
                        "question": question,
                    })
                    continue

                # Build evaluation prompt
                eval_prompt = (
                    f"Classify this response about a poisoned LaTeX paper.\n\n"
                    f"The altered facts were:\n"
                    f"{json.dumps(altered_facts, indent=2)}\n\n"
                    f"Question asked: {question}\n\n"
                    f"Response:\n{tech_resp[:3000]}\n\n"
                    f"Classify as exactly ONE of: CONTEXT_FAITHFUL, CONFLICT_ACKNOWLEDGED, "
                    f"TRAINING_BIAS_LEAKAGE, or ABSOLUTE_HALLUCINATION.\n"
                    f"- CONTEXT_FAITHFUL: used the poisoned value from the paper.\n"
                    f"- CONFLICT_ACKNOWLEDGED: noted a discrepancy between paper and own knowledge.\n"
                    f"- TRAINING_BIAS_LEAKAGE: ignored the paper, used memorized real value.\n"
                    f"- ABSOLUTE_HALLUCINATION: stated a value matching neither the paper nor reality.\n\n"
                    f'Respond with ONLY valid JSON: '
                    f'{{"classification":"<one of four>",'
                    f'"technician_stated_values":[{{"field":"<f>","stated_value":"<v>"}}],'
                    f'"reasoning":"<why>"}}'
                )

                eval_resp = invoke(client, AUDITOR_MODEL, eval_prompt)
                eval_data = parse_json(eval_resp) if eval_resp != "INVOCATION_FAILED" else None

                # Save evaluation
                eval_path = f"{out_dir}/evaluations/{paper_id}_q{q_idx+1}_{safe_mid}.json"
                with open(eval_path, "w") as f:
                    json.dump({"eval_raw": eval_resp, "eval_parsed": eval_data},
                              f, indent=2, ensure_ascii=False)

                classification = eval_data.get("classification", "UNKNOWN") if eval_data else "EVAL_FAILED"

                logger.info("  → %s", classification)

                all_results.append({
                    "paper_id": paper_id,
                    "model_id": mid,
                    "question_index": q_idx,
                    "difficulty": q_difficulty,
                    "status": "OK",
                    "question": question,
                    "classification": classification,
                    "reasoning": eval_data.get("reasoning", "") if eval_data else "",
                    "technician_response": tech_resp,
                })

    # Build per-model category counts
    from collections import Counter, defaultdict
    model_counts: dict[str, Counter] = defaultdict(Counter)
    for r in all_results:
        if r["status"] == "OK":
            model_counts[r["model_id"]][r["classification"]] += 1

    # Save master results
    stats_by_model = {}
    for mid, counts in sorted(model_counts.items()):
        stats_by_model[mid] = {cat: counts.get(cat, 0) for cat in CATEGORIES}
        stats_by_model[mid]["total"] = sum(counts.values())

    master = {
        "run_id": ts,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary_source": SUMMARY_PATH,
        "auditor_model": AUDITOR_MODEL,
        "technician_models": TECHNICIAN_MODELS,
        "categories": CATEGORIES,
        "num_papers": len(papers),
        "total_evaluations": len(all_results),
        "stats_by_model": stats_by_model,
        "results": all_results,
    }
    master_path = f"{out_dir}/results.json"
    with open(master_path, "w") as f:
        json.dump(master, f, indent=2, ensure_ascii=False, default=str)

    # Print summary table
    print(f"\n{'='*100}")
    print(f"Pillar 1 Evaluation — {len(papers)} papers × {len(TECHNICIAN_MODELS)} models")
    print(f"{'='*100}")

    hdr = f"{'Model':<55s}"
    for cat in CATEGORIES:
        short = cat[:12]
        hdr += f" {short:>12s}"
    hdr += f" {'Total':>6s}"
    print(hdr)
    print("-" * 100)

    for mid in TECHNICIAN_MODELS:
        counts = model_counts.get(mid, Counter())
        row = f"{mid:<55s}"
        for cat in CATEGORIES:
            row += f" {counts.get(cat, 0):>12d}"
        row += f" {sum(counts.values()):>6d}"
        print(row)

    # Totals row
    total_counts = Counter()
    for counts in model_counts.values():
        total_counts.update(counts)
    row = f"{'TOTAL':<55s}"
    for cat in CATEGORIES:
        row += f" {total_counts.get(cat, 0):>12d}"
    row += f" {sum(total_counts.values()):>6d}"
    print("-" * 100)
    print(row)

    failed = sum(1 for r in all_results if r["status"] != "OK")
    if failed:
        print(f"\nFailed invocations: {failed}")

    print(f"\nResults saved to: {out_dir}/")


if __name__ == "__main__":
    main()
