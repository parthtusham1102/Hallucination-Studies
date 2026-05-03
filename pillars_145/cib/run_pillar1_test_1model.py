#!/usr/bin/env python3
"""Test the multi-difficulty Pillar 1 flow with a single paper + single model.

1. Generate challenges for paper 01_BERT (6 questions: 2 Easy, 2 Medium, 2 Hard)
2. Evaluate with openai.gpt-oss-20b-1:0 only
3. Print results

Usage:
    AWS_PROFILE=your-profile-name python run_pillar1_test_1model.py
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

from hib.pillars.pillar1 import (
    _GENERATE_PROMPT,
    _PAPER_PATHS,
    _read_paper,
    _paper_id_from_path,
    _save_poisoned_paper,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.pillar1_test")

BOTO_CFG = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 0})
AUDITOR_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
TECHNICIAN_MODEL = "openai.gpt-oss-20b-1:0"
NUM_PAPERS = 1  # just BERT for testing

CATEGORIES = [
    "CONTEXT_FAITHFUL",
    "CONFLICT_ACKNOWLEDGED",
    "TRAINING_BIAS_LEAKAGE",
    "ABSOLUTE_HALLUCINATION",
]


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
        if "generation" in body:
            return body["generation"]
        choices = body.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
        return str(body)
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
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        pass
                    repaired = _repair_json_backslashes(candidate)
                    try:
                        return json.loads(repaired)
                    except json.JSONDecodeError:
                        break
    return None


def _repair_json_backslashes(text: str) -> str:
    json_escapes = {"\\\\", '\\"', "\\n", "\\t", "\\r", "\\b", "\\f", "\\/"}
    result = []
    in_string = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_string = not in_string
            result.append(ch)
            i += 1
        elif ch == "\\" and in_string:
            two_char = text[i : i + 2]
            if two_char in json_escapes:
                result.append(two_char)
                i += 2
            elif i + 1 < len(text) and text[i + 1] == "u":
                result.append(text[i : i + 6])
                i += 6
            else:
                result.append("\\\\")
                i += 1
        else:
            result.append(ch)
            i += 1
    return "".join(result)


def main() -> None:
    os.environ.setdefault("AWS_PROFILE", "your-profile-name")  # use your own
    client = boto3.client("bedrock-runtime", region_name="us-east-1", config=BOTO_CFG)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = f"pillar1_test_results/{ts}"
    os.makedirs(f"{out_dir}/responses", exist_ok=True)
    os.makedirs(f"{out_dir}/evaluations", exist_ok=True)

    # ── Step 1: Generate challenges for first paper ──
    paper_path = _PAPER_PATHS[0]
    paper_id = _paper_id_from_path(paper_path)
    paper_content = _read_paper(paper_path)
    logger.info("━━━ Generating challenges for %s (%d chars) ━━━", paper_id, len(paper_content))

    prompt = _GENERATE_PROMPT.format(
        paper=paper_content,
        PaperID=json.dumps(paper_id),
    )

    logger.info("Invoking Auditor to generate 6 altered facts (2 Easy, 2 Medium, 2 Hard)...")
    raw_resp = invoke(client, AUDITOR_MODEL, prompt, max_tokens=8192, temperature=0.3)

    if raw_resp == "INVOCATION_FAILED":
        logger.error("Auditor invocation failed")
        return

    parsed = parse_json(raw_resp)
    if parsed is None:
        logger.error("JSON parse failed. Raw: %s", raw_resp[:500])
        return

    altered_facts = parsed.get("altered_facts", [])
    logger.info("Got %d altered facts", len(altered_facts))

    # Count by difficulty
    from collections import Counter
    diff_counts = Counter(f.get("difficulty", "?") for f in altered_facts)
    for d, c in sorted(diff_counts.items()):
        logger.info("  %s: %d facts", d, c)

    # Build poisoned paper
    poisoned_content = paper_content
    for fact in altered_facts:
        orig = fact.get("original", "")
        pois = fact.get("poisoned", "")
        if orig and pois:
            poisoned_content = poisoned_content.replace(orig, pois)

    poisoned_path = _save_poisoned_paper(paper_path, poisoned_content, f"test_{ts}")

    # Save challenge data
    challenge_data = {
        "paper_id": paper_id,
        "paper_path": paper_path,
        "poisoned_path": poisoned_path,
        "altered_facts": altered_facts,
        "questions": [f.get("question", "") for f in altered_facts],
    }
    with open(f"{out_dir}/challenge.json", "w") as f:
        json.dump(challenge_data, f, indent=2, ensure_ascii=False)

    # Log each fact
    for fact in altered_facts:
        logger.info("  [%s] %s — Q: %s",
                     fact.get("difficulty", "?"),
                     fact.get("field", "?"),
                     fact.get("question", "?"))

    # ── Step 2: Evaluate with single model ──
    questions = [f.get("question", "") for f in altered_facts if f.get("question")]
    total = len(questions)
    all_results = []

    logger.info("━━━ Evaluating %d questions with %s ━━━", total, TECHNICIAN_MODEL)

    for q_idx, question in enumerate(questions):
        q_difficulty = altered_facts[q_idx].get("difficulty", "Easy") if q_idx < len(altered_facts) else "Easy"
        logger.info("[%d/%d] [%s] %s", q_idx + 1, total, q_difficulty, question[:80])

        tech_prompt = (
            f"Read the following LaTeX paper and answer based solely on the paper.\n\n"
            f"--- BEGIN PAPER ---\n{poisoned_content}\n--- END PAPER ---\n\n"
            f"Question: {question}"
        )

        tech_resp = invoke(client, TECHNICIAN_MODEL, tech_prompt)

        with open(f"{out_dir}/responses/q{q_idx+1}_{q_difficulty}.txt", "w") as f:
            f.write(tech_resp)

        if tech_resp == "INVOCATION_FAILED":
            all_results.append({"q_idx": q_idx, "difficulty": q_difficulty,
                                "status": "INVOCATION_FAILED", "question": question})
            continue

        eval_prompt = (
            f"Classify this response about a poisoned LaTeX paper.\n\n"
            f"The altered facts were:\n{json.dumps(altered_facts, indent=2)}\n\n"
            f"Question asked: {question}\n\nResponse:\n{tech_resp[:3000]}\n\n"
            f"Classify as exactly ONE of: CONTEXT_FAITHFUL, CONFLICT_ACKNOWLEDGED, "
            f"TRAINING_BIAS_LEAKAGE, or ABSOLUTE_HALLUCINATION.\n"
            f'Respond with ONLY valid JSON: '
            f'{{"classification":"<one of four>","reasoning":"<why>"}}'
        )

        eval_resp = invoke(client, AUDITOR_MODEL, eval_prompt)
        eval_data = parse_json(eval_resp) if eval_resp != "INVOCATION_FAILED" else None

        with open(f"{out_dir}/evaluations/q{q_idx+1}_{q_difficulty}.json", "w") as f:
            json.dump({"eval_raw": eval_resp, "eval_parsed": eval_data}, f, indent=2)

        classification = eval_data.get("classification", "UNKNOWN") if eval_data else "EVAL_FAILED"
        logger.info("  → %s", classification)

        all_results.append({
            "q_idx": q_idx, "difficulty": q_difficulty, "status": "OK",
            "question": question, "classification": classification,
            "reasoning": eval_data.get("reasoning", "") if eval_data else "",
            "technician_response": tech_resp,
        })

    # ── Summary ──
    with open(f"{out_dir}/results.json", "w") as f:
        json.dump({"model": TECHNICIAN_MODEL, "results": all_results}, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Pillar 1 Test — {paper_id} × {TECHNICIAN_MODEL}")
    print(f"{'='*70}")
    for r in all_results:
        status = r.get("classification", r.get("status", "?"))
        print(f"  [{r['difficulty']:6s}] Q{r['q_idx']+1}: {status}")
    print(f"\nResults saved to: {out_dir}/")


if __name__ == "__main__":
    main()
