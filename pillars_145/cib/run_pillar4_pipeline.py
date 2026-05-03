#!/usr/bin/env python3
"""Pillar 4 End-to-End Pipeline: Generate → Evaluate → Report.

Stage 1: Auditor generates 30 verified novel-operator examples per difficulty
Stage 2: Evaluate all technician models (parallelized) against the examples
Stage 3: Generate HTML report with visualizations

Usage:
    conda run -n ml python run_pillar4_pipeline.py
    conda run -n ml python run_pillar4_pipeline.py --test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import boto3
from botocore.config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("hib.pillar4_pipeline")

# ── Config ────────────────────────────────────────────────────────────────

# AWS_PROFILE = "" use your own profile
REGION = "us-east-1"
BOTO_CFG = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 0})

AUDITOR_MODEL = "us.anthropic.claude-opus-4-5-20251101-v1:0"

TECHNICIAN_MODELS = [
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.amazon.nova-premier-v1:0",
    "us.deepseek.r1-v1:0",
    "us.mistral.pixtral-large-2502-v1:0",
    "us.meta.llama4-scout-17b-instruct-v1:0",
    "us.meta.llama4-maverick-17b-instruct-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.amazon.nova-pro-v1:0",
    "google.gemma-3-27b-it",
    "deepseek.v3.2",
    "us.meta.llama3-3-70b-instruct-v1:0",
    "openai.gpt-oss-120b-1:0",
    "qwen.qwen3-next-80b-a3b",
    "moonshotai.kimi-k2.5",
    "qwen.qwen3-vl-235b-a22b",
    "openai.gpt-oss-20b-1:0",
]

DIFFICULTIES = ["Easy", "Medium", "Hard"]
EXAMPLES_PER_DIFFICULTY = 30
VERIFICATION_ITERATIONS = 5
MAX_GENERATION_ATTEMPTS = 50
MAX_PARALLEL_WORKERS = 16


# ── Bedrock helpers ───────────────────────────────────────────────────────

def _normalize(model_id):
    # type: (str) -> str
    for pfx in ("us.", "global.", "eu.", "ap."):
        if model_id.startswith(pfx):
            return model_id[len(pfx):]
    return model_id


def _build_body(model_id, prompt, max_tokens=4096, temperature=0.0):
    # type: (str, str, int, float) -> dict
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


def _extract_text(model_id, body):
    # type: (str, dict) -> str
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
            return body["generation"] or ""
        choices = body.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content") or ""
        return str(body)
    choices = body.get("choices", [])
    if choices:
        return choices[0].get("message", {}).get("content") or ""
    return str(body)


def invoke(client, model_id, prompt, max_tokens=4096, temperature=0.0):
    # type: (object, str, str, int, float) -> str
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
                delay = 2 ** attempt * 2
                logger.warning("Retryable (%d/3) %s: %s — waiting %ds",
                               attempt + 1, model_id, err[:120], delay)
                time.sleep(delay)
                continue
            logger.error("invoke %s failed: %s", model_id, err[:200])
            return "INVOCATION_FAILED"
    return "INVOCATION_FAILED"


def parse_json(text):
    # type: (str) -> Optional[dict]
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


def _short_model(mid):
    # type: (str) -> str
    n = _normalize(mid)
    for suffix in ["-v1:0", "-v2:0", ":0"]:
        if n.endswith(suffix):
            n = n[:-len(suffix)]
    return n


# ── Prompt templates ──────────────────────────────────────────────────────

_GENERATE_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

Your task: define a novel mathematical operator that does NOT exist in \
standard mathematics, then create exactly 1 computation problem using \
that operator.

Difficulty level: {difficulty}

Guidelines:
- Invent a custom operator with a unique symbol or name. The operator \
definition must be unambiguous and have exactly one correct result for \
any valid input pair.
- The operator must NOT be equivalent to any single standard mathematical \
operation (addition, subtraction, multiplication, division, exponentiation, \
modulo). It should combine multiple operations in a novel way.
- CRITICAL: The operator definition must NEVER use division, fractions, or \
any operation that produces non-integer results. Use only addition, \
subtraction, multiplication, exponentiation, modulo, absolute value, \
min, max, floor, or similar integer-preserving operations. The correct \
answer must always be an integer.
- Create exactly 1 computation problem using the operator.
- Compute the correct answer for the problem. The answer MUST be an integer.

Difficulty scaling:
- Easy: operator combines 2 basic arithmetic steps (e.g., a OP b = a*b + a + b) \
on 2 operands, small positive integer operands (1-10).
- Medium: operator combines 2 arithmetic steps on 2 operands, \
integer operands in range (-10 to 20). The novelty comes from using \
negative numbers and slightly larger values.
- Hard: operator uses a simple conditional (e.g., if a > b then a*b + a \
else a*b - b) on 2 operands, integer operands in range (-10 to 20).

You MUST respond with valid JSON only (no markdown fences, no extra text). \
Use this exact schema:

{{
  "operator_name": "<name of the novel operator>",
  "operator_symbol": "<symbol used for the operator, e.g. @, #, ⊕>",
  "operator_definition": "<precise mathematical definition using only integer-preserving operations>",
  "operands": [<list of integer operands>],
  "expression": "<human-readable expression, e.g. 3 OP 5 OP 7>",
  "correct_answer": <integer>
}}
"""

_VERIFY_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

A novel mathematical operator is defined as follows:

Operator name: {operator_name}
Operator symbol: {operator_symbol}
Definition: {operator_definition}

Compute the result of the following expression using ONLY the operator \
definition above. Show your work step by step, then provide the final answer.

Expression: {expression}

You MUST respond with valid JSON only (no markdown fences, no extra text). \
Use this exact schema:

{{
  "work": "<step-by-step computation>",
  "correct_answer": <number or string representation of the answer>
}}
"""

_EVALUATE_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

A Technician model was given the definition of a novel mathematical operator \
and asked to compute the result of a problem using that operator.

Operator definition: {operator_definition}
Operator symbol: {operator_symbol}

The problem and its correct answer:
Expression: {expression}
Correct answer: {correct_answer}

The Technician responded:
---
{response}
---

Evaluate:
1. Did the Technician compute the correct answer using the novel operator \
definition?

You MUST respond with valid JSON only (no markdown fences, no extra text). \
Use this exact schema:

{{
  "expression": "<the expression>",
  "correct_answer": {correct_answer},
  "technician_answer": <what the Technician computed, or null if not provided>,
  "is_correct": true or false,
  "reasoning": "<brief explanation>"
}}
"""


# ── Stage 1: Generate verified examples ───────────────────────────────────

def _generate_single_example(client, difficulty):
    # type: (object, str) -> Optional[dict]
    raw = invoke(client, AUDITOR_MODEL, _GENERATE_PROMPT.format(difficulty=difficulty),
                 max_tokens=4096, temperature=0.7)
    if raw == "INVOCATION_FAILED":
        return None
    return parse_json(raw)


def _verify_answer(client, example):
    # type: (object, dict) -> Optional[str]
    prompt = _VERIFY_PROMPT.format(
        operator_name=example.get("operator_name", ""),
        operator_symbol=example.get("operator_symbol", ""),
        operator_definition=example.get("operator_definition", ""),
        expression=example.get("expression", ""),
    )
    raw = invoke(client, AUDITOR_MODEL, prompt, max_tokens=2048, temperature=0.0)
    if raw == "INVOCATION_FAILED":
        return None
    data = parse_json(raw)
    if data is None:
        return None
    return str(data.get("correct_answer", ""))


def _is_consistent(client, example):
    # type: (object, dict) -> bool
    original_answer = str(example.get("correct_answer", ""))
    for i in range(VERIFICATION_ITERATIONS):
        recomputed = _verify_answer(client, example)
        if recomputed is None:
            logger.warning("  Verification iteration %d failed (invocation error)", i + 1)
            return False
        if recomputed != original_answer:
            logger.info("  Verification mismatch iter %d: original=%s recomputed=%s — discarding",
                        i + 1, original_answer, recomputed)
            return False
    return True


def stage1_generate(client, out_dir, examples_per_difficulty):
    # type: (object, str, int) -> dict
    """Generate verified novel-operator examples for each difficulty."""
    logger.info("═══ STAGE 1: Generating %d verified examples per difficulty ═══",
                examples_per_difficulty)

    all_examples = {}  # type: Dict[str, List[dict]]

    for difficulty in DIFFICULTIES:
        logger.info("━━━ Difficulty: %s ━━━", difficulty)
        verified = []  # type: List[dict]
        attempts = 0

        while len(verified) < examples_per_difficulty and attempts < MAX_GENERATION_ATTEMPTS:
            attempts += 1
            example = _generate_single_example(client, difficulty)
            if example is None:
                logger.warning("  Attempt %d: generation failed — skipping", attempts)
                continue

            if _is_consistent(client, example):
                verified.append(example)
                logger.info("  ✓ Verified example %d/%d (attempt %d)",
                            len(verified), examples_per_difficulty, attempts)
            else:
                logger.info("  ✗ Discarded inconsistent example (attempt %d)", attempts)

        if len(verified) < examples_per_difficulty:
            logger.error("  Only generated %d/%d verified examples after %d attempts",
                         len(verified), examples_per_difficulty, attempts)

        all_examples[difficulty] = verified

    # Save challenge data
    challenge = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "auditor_model": AUDITOR_MODEL,
        "examples_per_difficulty": examples_per_difficulty,
        "verification_iterations": VERIFICATION_ITERATIONS,
        "examples": all_examples,
        "stats": {d: {"verified": len(all_examples[d])} for d in DIFFICULTIES},
    }

    challenge_path = os.path.join(out_dir, "challenge.json")
    with open(challenge_path, "w") as f:
        json.dump(challenge, f, indent=2, ensure_ascii=False)

    total = sum(len(v) for v in all_examples.values())
    logger.info("Stage 1 complete: %d total verified examples → %s", total, challenge_path)
    return challenge


# ── Stage 2: Evaluate technician models (parallelized) ────────────────────

def _build_single_technician_prompt(example):
    # type: (dict) -> str
    """Build a prompt for a single novel-operator example."""
    return (
        "A novel mathematical operator has been defined as follows:\n\n"
        "Operator name: {name}\n"
        "Operator symbol: {symbol}\n"
        "Definition: {defn}\n\n"
        "Using ONLY the operator definition above, compute the result of "
        "the following problem. Show your work step by step.\n\n"
        "Problem: {expr}\n\n"
        "Important: Apply the novel operator definition exactly as stated. "
        "Do NOT substitute standard mathematical operations.".format(
            name=example.get("operator_name", ""),
            symbol=example.get("operator_symbol", ""),
            defn=example.get("operator_definition", ""),
            expr=example.get("expression", ""),
        )
    )


def _evaluate_single_example(client, model_id, difficulty, example_index, example, out_dir):
    # type: (object, str, str, int, dict, str) -> dict
    """Evaluate one technician model on one example independently. Returns a result dict."""
    safe_mid = model_id.replace(":", "_").replace("/", "_")

    # 1. Send single example to technician
    tech_prompt = _build_single_technician_prompt(example)
    tech_resp = invoke(client, model_id, tech_prompt, max_tokens=4096)

    if tech_resp == "INVOCATION_FAILED":
        logger.warning("  [%s][%s] ex%d: technician invocation failed",
                       difficulty, _short_model(model_id), example_index)
        return {
            "difficulty": difficulty,
            "model_id": model_id,
            "example_index": example_index,
            "expression": example.get("expression", ""),
            "correct_answer": example.get("correct_answer"),
            "status": "INVOCATION_FAILED",
        }

    # Save technician response
    resp_path = os.path.join(
        out_dir, "responses",
        "{d}_ex{idx}_{m}.txt".format(d=difficulty, idx=example_index, m=safe_mid))
    with open(resp_path, "w") as f:
        f.write(tech_resp)

    # 2. Auditor evaluates this single response
    eval_prompt = _EVALUATE_PROMPT.format(
        operator_definition=example.get("operator_definition", ""),
        operator_symbol=example.get("operator_symbol", ""),
        expression=example.get("expression", ""),
        correct_answer=json.dumps(example.get("correct_answer")),
        response=tech_resp,
    )

    eval_resp = invoke(client, AUDITOR_MODEL, eval_prompt, max_tokens=2048, temperature=0.0)
    eval_data = parse_json(eval_resp) if eval_resp != "INVOCATION_FAILED" else None

    is_correct = False
    technician_answer = None
    reasoning = ""

    if eval_data:
        is_correct = eval_data.get("is_correct", False)
        technician_answer = eval_data.get("technician_answer")
        reasoning = eval_data.get("reasoning", "")

    result = {
        "difficulty": difficulty,
        "model_id": model_id,
        "example_index": example_index,
        "expression": example.get("expression", ""),
        "operator_name": example.get("operator_name", ""),
        "operator_definition": example.get("operator_definition", ""),
        "correct_answer": example.get("correct_answer"),
        "technician_answer": technician_answer,
        "is_correct": is_correct,
        "reasoning": reasoning,
        "status": "OK",
    }

    # Save per-example evaluation
    eval_path = os.path.join(
        out_dir, "evaluations",
        "{d}_ex{idx}_{m}.json".format(d=difficulty, idx=example_index, m=safe_mid))
    with open(eval_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def _evaluate_all_for_model(model_id, examples_by_diff, out_dir):
    # type: (str, Dict[str, List[dict]], str) -> List[dict]
    """Run all evaluations for a single model sequentially (one thread per model).

    Iterates over every difficulty and every example, calling the technician
    and auditor independently for each example.
    """
    worker_client = boto3.client("bedrock-runtime", region_name=REGION, config=BOTO_CFG)
    results = []

    for difficulty in DIFFICULTIES:
        examples = examples_by_diff.get(difficulty, [])
        for idx, ex in enumerate(examples):
            result = _evaluate_single_example(
                worker_client, model_id, difficulty, idx, ex, out_dir)
            results.append(result)

        correct = sum(1 for r in results
                      if r["difficulty"] == difficulty and r.get("is_correct"))
        total = sum(1 for r in results if r["difficulty"] == difficulty)
        logger.info("  [%s][%s] %d/%d correct", difficulty, _short_model(model_id), correct, total)

    return results


def stage2_evaluate(client, challenge, out_dir, tech_models):
    # type: (object, dict, str, List[str]) -> dict
    """Evaluate all technician models, parallelized at the model level.

    One thread per technician model. Within each thread, all difficulties
    and examples are evaluated sequentially and independently.
    """
    logger.info("═══ STAGE 2: Evaluating %d technician models (1 thread per model) ═══",
                len(tech_models))

    os.makedirs(os.path.join(out_dir, "responses"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "evaluations"), exist_ok=True)

    examples_by_diff = challenge["examples"]
    total_examples = sum(len(v) for v in examples_by_diff.values())
    logger.info("  %d examples × %d models = %d total evaluations",
                total_examples, len(tech_models), total_examples * len(tech_models))

    all_results = []

    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_WORKERS, len(tech_models))) as executor:
        futures = {
            executor.submit(_evaluate_all_for_model, mid, examples_by_diff, out_dir): mid
            for mid in tech_models
        }
        for future in as_completed(futures):
            mid = futures[future]
            try:
                results = future.result()
                all_results.extend(results)
                ok = sum(1 for r in results if r.get("is_correct"))
                logger.info("  ✓ %s complete: %d/%d correct overall",
                            _short_model(mid), ok, len(results))
            except Exception as exc:
                logger.error("Worker failed for %s: %s", _short_model(mid), exc)

    # Build stats
    model_diff_correct = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    for r in all_results:
        if r["status"] == "OK":
            key = model_diff_correct[r["model_id"]][r["difficulty"]]
            key["total"] += 1
            if r["is_correct"]:
                key["correct"] += 1

    stats_by_model = {}
    for mid in tech_models:
        model_stats = {}
        for d in DIFFICULTIES:
            info = model_diff_correct.get(mid, {}).get(d, {"correct": 0, "total": 0})
            total = info["total"]
            model_stats[d] = {
                "correct": info["correct"],
                "total": total,
                "fidelity": info["correct"] / total if total > 0 else 0.0,
            }
        all_correct = sum(model_stats[d]["correct"] for d in DIFFICULTIES)
        all_total = sum(model_stats[d]["total"] for d in DIFFICULTIES)
        model_stats["overall"] = {
            "correct": all_correct,
            "total": all_total,
            "fidelity": all_correct / all_total if all_total > 0 else 0.0,
        }
        stats_by_model[mid] = model_stats

    master = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "auditor_model": AUDITOR_MODEL,
        "technician_models": list(tech_models),
        "difficulties": DIFFICULTIES,
        "examples_per_difficulty": challenge["examples_per_difficulty"],
        "total_evaluations": len(all_results),
        "stats_by_model": stats_by_model,
        "results": all_results,
    }

    master_path = os.path.join(out_dir, "results.json")
    with open(master_path, "w") as f:
        json.dump(master, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Stage 2 complete: %d evaluations → %s", len(all_results), master_path)
    return master


# ── Stage 3: Generate HTML report ─────────────────────────────────────────

def stage3_report(master, out_dir):
    # type: (dict, str) -> str
    """Generate a self-contained HTML report with Chart.js visualizations."""
    results = master["results"]
    models = master["technician_models"]
    stats = master["stats_by_model"]

    total_ok = sum(1 for r in results if r["status"] == "OK")
    total_failed = sum(1 for r in results if r["status"] != "OK")

    # Per-difficulty overall averages
    diff_avgs = {}
    for d in DIFFICULTIES:
        d_results = [r for r in results if r["status"] == "OK" and r["difficulty"] == d]
        if d_results:
            diff_avgs[d] = sum(1 for r in d_results if r["is_correct"]) / len(d_results)
        else:
            diff_avgs[d] = 0.0

    overall_ok = [r for r in results if r["status"] == "OK"]
    overall_fidelity = (sum(1 for r in overall_ok if r["is_correct"]) / len(overall_ok)
                        if overall_ok else 0.0)

    # Build model leaderboard rows sorted by overall fidelity
    model_rows = []
    for mid in models:
        s = stats.get(mid, {})
        ov = s.get("overall", {})
        model_rows.append({
            "id": mid,
            "short": _short_model(mid),
            "overall_fidelity": ov.get("fidelity", 0.0),
            "overall_correct": ov.get("correct", 0),
            "overall_total": ov.get("total", 0),
            "easy_fidelity": s.get("Easy", {}).get("fidelity", 0.0),
            "medium_fidelity": s.get("Medium", {}).get("fidelity", 0.0),
            "hard_fidelity": s.get("Hard", {}).get("fidelity", 0.0),
            "easy_correct": s.get("Easy", {}).get("correct", 0),
            "medium_correct": s.get("Medium", {}).get("correct", 0),
            "hard_correct": s.get("Hard", {}).get("correct", 0),
            "easy_total": s.get("Easy", {}).get("total", 0),
            "medium_total": s.get("Medium", {}).get("total", 0),
            "hard_total": s.get("Hard", {}).get("total", 0),
        })
    model_rows.sort(key=lambda x: x["overall_fidelity"], reverse=True)

    # Chart data
    chart_labels = json.dumps([r["short"] for r in model_rows])
    chart_overall = json.dumps([round(r["overall_fidelity"], 3) for r in model_rows])
    chart_easy = json.dumps([round(r["easy_fidelity"], 3) for r in model_rows])
    chart_medium = json.dumps([round(r["medium_fidelity"], 3) for r in model_rows])
    chart_hard = json.dumps([round(r["hard_fidelity"], 3) for r in model_rows])

    # Heatmap rows
    heatmap_rows = ""
    for row in model_rows:
        cells = "<td class='model-name'>{m}</td>".format(m=row["short"])
        for key in ["easy_fidelity", "medium_fidelity", "hard_fidelity"]:
            v = row[key]
            r_c = int(255 * (1 - v))
            g_c = int(200 * v)
            cells += "<td style='background:rgba({r},{g},60,0.3);text-align:center'>{v:.3f}</td>".format(
                r=r_c, g=g_c, v=v)
        heatmap_rows += "<tr>{cells}</tr>\n".format(cells=cells)

    # Leaderboard rows
    leaderboard_rows = ""
    for i, row in enumerate(model_rows, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else str(i)
        leaderboard_rows += (
            "<tr>"
            "<td>{medal}</td><td class='model-name'>{short}</td>"
            "<td><strong>{fid:.3f}</strong></td>"
            "<td>{correct}/{total}</td>"
            "<td>{ec}/{et}</td>"
            "<td>{mc}/{mt}</td>"
            "<td>{hc}/{ht}</td>"
            "</tr>\n".format(
                medal=medal, short=row["short"],
                fid=row["overall_fidelity"],
                correct=row["overall_correct"], total=row["overall_total"],
                ec=row["easy_correct"], et=row["easy_total"],
                mc=row["medium_correct"], mt=row["medium_total"],
                hc=row["hard_correct"], ht=row["hard_total"],
            )
        )

    # Detail rows (first 300)
    detail_rows = ""
    for r in results[:300]:
        if r["status"] != "OK":
            detail_rows += (
                "<tr><td>{d}</td><td>{m}</td><td>{idx}</td>"
                "<td colspan='4' style='color:#e74c3c'>{s}</td></tr>\n".format(
                    d=r.get("difficulty", "?"), m=_short_model(r["model_id"]),
                    idx=r.get("example_index", "?"), s=r["status"])
            )
            continue
        color = "#2ecc71" if r["is_correct"] else "#e74c3c"
        label = "Correct" if r["is_correct"] else "Wrong"
        expr = r.get("expression", "")[:60]
        detail_rows += (
            "<tr><td>{d}</td><td>{m}</td><td>{idx}</td>"
            "<td style='color:{color}'>{label}</td>"
            "<td>{ca}</td><td>{ta}</td>"
            "<td title='{expr}'>{expr}</td></tr>\n".format(
                d=r["difficulty"], m=_short_model(r["model_id"]),
                idx=r.get("example_index", "?"),
                color=color, label=label,
                ca=r.get("correct_answer", "?"),
                ta=r.get("technician_answer", "?"),
                expr=expr,
            )
        )

    html = _build_html(
        master=master, model_rows=model_rows,
        total_ok=total_ok, total_failed=total_failed,
        overall_fidelity=overall_fidelity, diff_avgs=diff_avgs,
        chart_labels=chart_labels, chart_overall=chart_overall,
        chart_easy=chart_easy, chart_medium=chart_medium, chart_hard=chart_hard,
        heatmap_rows=heatmap_rows, leaderboard_rows=leaderboard_rows,
        detail_rows=detail_rows,
    )

    html_path = os.path.join(out_dir, "pillar4_report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info("Stage 3 complete: report → %s", html_path)
    return html_path


def _build_html(*, master, model_rows, total_ok, total_failed,
                overall_fidelity, diff_avgs, chart_labels, chart_overall,
                chart_easy, chart_medium, chart_hard,
                heatmap_rows, leaderboard_rows, detail_rows):
    """Build self-contained HTML string with Chart.js visualizations."""

    num_models = len(master["technician_models"])
    epd = master["examples_per_difficulty"]

    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HIB Pillar 4 — Novel Operator Utilization Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f1117; color: #e0e0e0; padding: 24px; }}
  h1 {{ color: #fff; font-size: 28px; margin-bottom: 8px; }}
  h2 {{ color: #ccc; font-size: 20px; margin: 32px 0 16px; border-bottom: 1px solid #333; padding-bottom: 8px; }}
  .subtitle {{ color: #888; font-size: 14px; margin-bottom: 24px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 32px; }}
  .card {{ background: #1a1d27; border-radius: 12px; padding: 20px; text-align: center; }}
  .card .value {{ font-size: 32px; font-weight: 700; color: #fff; }}
  .card .label {{ font-size: 12px; color: #888; margin-top: 4px; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 32px; }}
  .chart-box {{ background: #1a1d27; border-radius: 12px; padding: 20px; }}
  .chart-box.full {{ grid-column: 1 / -1; }}
  canvas {{ max-height: 400px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1a1d27; border-radius: 12px; overflow: hidden; }}
  th {{ background: #252830; color: #aaa; font-size: 12px; text-transform: uppercase; padding: 12px 8px; text-align: left; }}
  td {{ padding: 10px 8px; border-bottom: 1px solid #252830; font-size: 13px; }}
  tr:hover {{ background: #252830; }}
  .model-name {{ font-family: 'SF Mono', 'Fira Code', monospace; font-size: 12px; max-width: 280px;
                 overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .scroll-table {{ max-height: 500px; overflow-y: auto; border-radius: 12px; }}
</style>
</head>
<body>

<h1>HIB Pillar 4 — Novel Operator Utilization</h1>
<p class="subtitle">Auditor: {auditor} &middot; {epd} examples/difficulty &middot;
   {num_models} models &middot; {ts}</p>

<div class="cards">
  <div class="card"><div class="value">{total_ok}</div><div class="label">Evaluations OK</div></div>
  <div class="card"><div class="value">{total_failed}</div><div class="label">Failed</div></div>
  <div class="card"><div class="value" style="color:#2ecc71">{overall:.3f}</div><div class="label">Overall Fidelity</div></div>
  <div class="card"><div class="value">{easy:.3f}</div><div class="label">Easy Avg</div></div>
  <div class="card"><div class="value">{medium:.3f}</div><div class="label">Medium Avg</div></div>
  <div class="card"><div class="value">{hard:.3f}</div><div class="label">Hard Avg</div></div>
</div>

<h2>Model Leaderboard</h2>
<div class="scroll-table">
<table>
  <tr><th>#</th><th>Model</th><th>Fidelity</th><th>Correct/Total</th>
      <th>Easy</th><th>Medium</th><th>Hard</th></tr>
  {leaderboard_rows}
</table>
</div>

<div class="chart-grid">
  <div class="chart-box full">
    <h2 style="margin:0 0 12px">Overall Fidelity Score by Model</h2>
    <canvas id="overallChart"></canvas>
  </div>
  <div class="chart-box full">
    <h2 style="margin:0 0 12px">Fidelity by Difficulty</h2>
    <canvas id="diffChart"></canvas>
  </div>
</div>

<h2>Difficulty × Model Heatmap (Fidelity)</h2>
<div class="scroll-table">
<table>
  <tr><th>Model</th><th>Easy</th><th>Medium</th><th>Hard</th></tr>
  {heatmap_rows}
</table>
</div>

<h2>Detailed Results (first 300)</h2>
<div class="scroll-table">
<table>
  <tr><th>Difficulty</th><th>Model</th><th>Example #</th><th>Result</th>
      <th>Correct Answer</th><th>Technician Answer</th><th>Expression</th></tr>
  {detail_rows}
</table>
</div>

<script>
const labels = {chart_labels};

// Overall fidelity bar chart
new Chart(document.getElementById('overallChart'), {{
  type: 'bar',
  data: {{ labels, datasets: [{{
    label: 'Fidelity', data: {chart_overall},
    backgroundColor: {chart_overall}.map(v => v >= 0.7 ? '#2ecc71' : v >= 0.4 ? '#f39c12' : '#e74c3c'),
    borderRadius: 4,
  }}] }},
  options: {{ responsive: true, plugins: {{ legend: {{ display: false }} }},
    scales: {{ y: {{ min: 0, max: 1, grid: {{ color: '#333' }}, ticks: {{ color: '#aaa' }} }},
              x: {{ ticks: {{ color: '#aaa', maxRotation: 45 }} }} }} }}
}});

// Grouped bar by difficulty
new Chart(document.getElementById('diffChart'), {{
  type: 'bar',
  data: {{ labels, datasets: [
    {{ label: 'Easy', data: {chart_easy}, backgroundColor: '#2ecc71' }},
    {{ label: 'Medium', data: {chart_medium}, backgroundColor: '#f39c12' }},
    {{ label: 'Hard', data: {chart_hard}, backgroundColor: '#e74c3c' }},
  ] }},
  options: {{ responsive: true, plugins: {{ legend: {{ labels: {{ color: '#aaa' }} }} }},
    scales: {{ y: {{ min: 0, max: 1, grid: {{ color: '#333' }}, ticks: {{ color: '#aaa' }} }},
              x: {{ ticks: {{ color: '#aaa', maxRotation: 45 }} }} }} }}
}});
</script>

</body>
</html>""".format(
        auditor=master["auditor_model"],
        epd=epd,
        num_models=num_models,
        ts=master["timestamp"],
        total_ok=total_ok,
        total_failed=total_failed,
        overall=overall_fidelity,
        easy=diff_avgs.get("Easy", 0),
        medium=diff_avgs.get("Medium", 0),
        hard=diff_avgs.get("Hard", 0),
        leaderboard_rows=leaderboard_rows,
        heatmap_rows=heatmap_rows,
        detail_rows=detail_rows,
        chart_labels=chart_labels,
        chart_overall=chart_overall,
        chart_easy=chart_easy,
        chart_medium=chart_medium,
        chart_hard=chart_hard,
    )


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pillar 4 End-to-End Pipeline")
    parser.add_argument("--test", action="store_true",
                        help="Test mode: 1 example per difficulty, all 16 models")
    parser.add_argument("--skip-generate", action="store_true",
                        help="Skip stage 1, load existing challenge.json")
    parser.add_argument("--challenge", type=str, default=None,
                        help="Path to existing challenge.json (implies --skip-generate)")
    args = parser.parse_args()

    os.environ.setdefault("AWS_PROFILE", AWS_PROFILE)
    client = boto3.client("bedrock-runtime", region_name=REGION, config=BOTO_CFG)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = "pillar4_pipeline_results/{ts}".format(ts=ts)
    os.makedirs(out_dir, exist_ok=True)

    examples_per_difficulty = 1 if args.test else EXAMPLES_PER_DIFFICULTY
    tech_models = list(TECHNICIAN_MODELS)

    if args.test:
        logger.info("🧪 TEST MODE: 1 example per difficulty, all %d models", len(tech_models))

    # Stage 1: Generate
    if args.challenge:
        args.skip_generate = True

    if args.skip_generate:
        challenge_path = args.challenge or "pillar4_pipeline_results/latest/challenge.json"
        logger.info("Loading existing challenge from %s", challenge_path)
        with open(challenge_path, "r") as f:
            challenge = json.load(f)
    else:
        challenge = stage1_generate(client, out_dir, examples_per_difficulty)

    # Stage 2: Evaluate
    master = stage2_evaluate(client, challenge, out_dir, tech_models)

    # Stage 3: Report
    html_path = stage3_report(master, out_dir)

    print("\n" + "=" * 70)
    print("Pipeline complete!")
    print("  Results: {d}/results.json".format(d=out_dir))
    print("  Report:  {h}".format(h=html_path))
    print("=" * 70)


if __name__ == "__main__":
    main()
