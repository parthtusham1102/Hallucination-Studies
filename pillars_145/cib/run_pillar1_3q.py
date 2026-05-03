#!/usr/bin/env python3
"""Generate 3 Pillar 1 challenges using the first 3 real papers.

Usage:
    AWS_PROFILE=your-profile-name python run_pillar1_3q.py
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
logger = logging.getLogger("hib.pillar1_3q")

BOTO_CFG = Config(read_timeout=300, connect_timeout=10, retries={"max_attempts": 0})
AUDITOR_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
NUM_PAPERS = 3  # first 3 papers


def invoke(client, model_id: str, prompt: str, max_tokens: int = 8192, temperature: float = 0.3) -> str:
    from botocore.exceptions import ClientError
    for attempt in range(3):
        try:
            resp = client.invoke_model(
                modelId=model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": prompt}],
                }),
            )
            body = json.loads(resp["body"].read())
            return "\n".join(
                b["text"] for b in body.get("content", []) if b.get("type") == "text"
            )
        except Exception as exc:
            err = str(exc)
            if "Throttling" in err or "ServiceUnavailable" in err:
                delay = 2 ** attempt
                logger.warning("Retryable (%d/3): %s — waiting %ds", attempt + 1, err[:120], delay)
                time.sleep(delay)
                continue
            logger.error("invoke failed: %s", err[:200])
            return "INVOCATION_FAILED"
    return "INVOCATION_FAILED"


def parse_json(text: str) -> dict | None:
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Strip markdown fences
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    inner = m.group(1) if m else text
    try:
        return json.loads(inner)
    except json.JSONDecodeError:
        pass
    # Try to extract JSON object by brace matching, then repair LaTeX escapes
    start = inner.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(inner)):
            if inner[i] == "{":
                depth += 1
            elif inner[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = inner[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        pass
                    # Repair: escape unescaped backslashes inside JSON string values
                    # This handles LaTeX like \footnote, \cite, \textbf etc.
                    repaired = _repair_json_backslashes(candidate)
                    try:
                        return json.loads(repaired)
                    except json.JSONDecodeError:
                        break
    return None


def _repair_json_backslashes(text: str) -> str:
    """Escape unescaped backslashes inside JSON string values.

    Handles LaTeX commands like \\footnote, \\cite, \\textbf that the LLM
    puts into JSON strings without proper escaping.
    """
    # Known JSON escape sequences that should NOT be double-escaped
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
            # Check if this is already a valid JSON escape
            two_char = text[i : i + 2]
            if two_char in json_escapes:
                result.append(two_char)
                i += 2
            elif i + 1 < len(text) and text[i + 1] == "u":
                # Unicode escape \uXXXX — keep as-is
                result.append(text[i : i + 6])
                i += 6
            else:
                # Unescaped backslash (LaTeX command) — double it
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
    out_dir = f"pillar1_3q_results/{ts}"
    os.makedirs(out_dir, exist_ok=True)

    papers = _PAPER_PATHS[:NUM_PAPERS]
    results = []

    for idx, paper_path in enumerate(papers, 1):
        paper_id = _paper_id_from_path(paper_path)
        logger.info("━━━ [%d/%d] Paper: %s ━━━", idx, NUM_PAPERS, paper_id)

        paper_content = _read_paper(paper_path)
        logger.info("  Read %d chars from %s", len(paper_content), paper_path)

        prompt = _GENERATE_PROMPT.format(
            paper=paper_content,
            PaperID=json.dumps(paper_id),
        )

        logger.info("  Invoking Auditor (%s) ...", AUDITOR_MODEL)
        raw_resp = invoke(client, AUDITOR_MODEL, prompt, max_tokens=8192, temperature=0.3)

        if raw_resp == "INVOCATION_FAILED":
            logger.error("  FAILED for %s", paper_id)
            results.append({"paper_id": paper_id, "status": "INVOCATION_FAILED"})
            continue

        parsed = parse_json(raw_resp)
        if parsed is None:
            logger.error("  JSON parse failed for %s. Raw: %s", paper_id, raw_resp[:300])
            results.append({"paper_id": paper_id, "status": "PARSE_FAILED", "raw": raw_resp[:500]})
            continue

        # Build poisoned paper via find-and-replace
        challenge_id = f"{paper_id}_{ts}"
        altered_facts = parsed.get("altered_facts", [])
        poisoned_content = paper_content
        for fact in altered_facts:
            orig_passage = fact.get("original", "")
            poisoned_passage = fact.get("poisoned", "")
            if orig_passage and poisoned_passage:
                poisoned_content = poisoned_content.replace(orig_passage, poisoned_passage)

        poisoned_path = _save_poisoned_paper(paper_path, poisoned_content, challenge_id)

        questions = [f.get("question", "") for f in altered_facts if f.get("question")]

        # Log passage lengths for verification
        for fact in altered_facts:
            orig_len = len(fact.get("original", ""))
            pois_len = len(fact.get("poisoned", ""))
            logger.info("  Fact '%s': original=%d chars, poisoned=%d chars",
                        fact.get("field", "?"), orig_len, pois_len)

        result = {
            "paper_id": paper_id,
            "paper_path": paper_path,
            "status": "OK",
            "difficulty": "Easy,Medium,Hard",
            "poisoned_path": poisoned_path,
            "original_paper_chars": len(paper_content),
            "poisoned_paper_chars": len(poisoned_content),
            "altered_facts": altered_facts,
            "questions": questions,
        }
        results.append(result)

        # Save individual challenge
        ch_path = os.path.join(out_dir, f"{paper_id}_challenge.json")
        with open(ch_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        logger.info("  OK — %d altered facts, %d questions", len(altered_facts), len(questions))
        for fact in altered_facts:
            logger.info("    [%s] Q: %s", fact.get("difficulty", "?"), fact.get("question", ""))

    # Save summary
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "timestamp": ts,
            "difficulty": "Easy,Medium,Hard",
            "auditor_model": AUDITOR_MODEL,
            "num_papers": NUM_PAPERS,
            "results": results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Pillar 1 — Generated {sum(1 for r in results if r['status']=='OK')}/{NUM_PAPERS} challenges")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['paper_id']}: {r['status']}")
        if r["status"] == "OK":
            for fact in r.get("altered_facts", []):
                print(f"    [{fact.get('difficulty', '?')}] → {fact.get('question', '')}")
    print(f"\nResults saved to: {out_dir}/")


if __name__ == "__main__":
    main()
