#!/usr/bin/env python3
"""Create poisoned paper .txt files by applying find-and-replace from summary.json.

Reads the summary JSON, and for each paper with status "OK":
  1. Reads the original .txt from paper_path
  2. Replaces each altered_fact's "original" passage with its "poisoned" passage
  3. Saves the result to data/pillar1/poisoned_tex/<paper_id>.txt
"""

import json
import os
import sys

SUMMARY_PATH = "pillar1_3q_results/20260317_033735/summary.json"
OUTPUT_DIR = "data/pillar1/poisoned_tex"


def _fix_json_latex(text: str) -> str:
    """Restore JSON-mangled LaTeX escape sequences.

    JSON interprets \\f as form-feed (0x0C) and \\b as backspace (0x08).
    When LaTeX commands like \\footnote or \\begin are stored in JSON,
    these get decoded as control characters. This reverses that.
    Only fixes \\f and \\b since \\n, \\t, \\r are legitimate whitespace.
    """
    return text.replace("\f", "\\f").replace("\b", "\\b")


def main() -> None:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for result in summary["results"]:
        if result.get("status") != "OK":
            print(f"SKIP {result['paper_id']}: status={result.get('status')}")
            continue

        paper_path = result["paper_path"]
        paper_id = result["paper_id"]

        with open(paper_path, "r", encoding="utf-8") as f:
            content = f.read()

        replacements = 0
        for fact in result.get("altered_facts", []):
            orig_raw = fact.get("original", "")
            pois_raw = fact.get("poisoned", "")
            # Fix JSON-mangled LaTeX escapes
            orig = _fix_json_latex(orig_raw)
            pois = _fix_json_latex(pois_raw)
            if orig and pois and orig in content:
                content = content.replace(orig, pois)
                replacements += 1
                print(f"  [{paper_id}] Replaced: {fact.get('field', '?')} "
                      f"({len(orig)} chars)")
            elif orig and orig not in content:
                print(f"  [{paper_id}] WARNING: original passage not found "
                      f"for '{fact.get('field', '?')}'")

        out_path = os.path.join(OUTPUT_DIR, f"{paper_id}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"  [{paper_id}] Saved → {out_path} "
              f"({replacements} replacements, {len(content)} chars)")

    print(f"\nDone. Poisoned files in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
