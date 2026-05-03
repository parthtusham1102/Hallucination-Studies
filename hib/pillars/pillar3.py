"""Pillar 3 — Long Context (Variable Needle-in-a-Haystack).

Redesigned to test each model across escalating context lengths using real
book content from data/pillar_3/*.json files.  For each token level, 5
samples are generated.  Global_Key is buried programmatically at 92% depth
and the Auditor only creates the equation.  Per-model early stopping:
- Skip if context window is exceeded.
- Stop escalating if all 5 samples at a level fail (fidelity == 0.0).

Requirements: 4.1–4.6
"""

from __future__ import annotations

import glob
import json
import logging
import math
import os
import random
import uuid
from typing import TYPE_CHECKING

from hib.models import (
    ChallengeMaterial,
    DifficultyLevel,
    FailureFlag,
    TestResult,
)
from hib.pillars import BasePillar
from hib.pillars.scoring import pillar3_score

if TYPE_CHECKING:
    from hib.manager import HIB_Manager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> str:
    """Extract JSON from a response that may be wrapped in markdown fences.

    Handles responses like:
      ```json\n{...}\n```
      ```\n{...}\n```
      or bare JSON
    """
    import re
    # Try to find JSON inside markdown code fences
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Try to find a JSON object directly
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Copyright refusal detection
# ---------------------------------------------------------------------------

_COPYRIGHT_REFUSAL_PHRASES = [
    "copyright",
    "copyrighted material",
    "intellectual property",
    "can't provide information",
    "cannot reproduce",
    "i'm not able to process",
    "respect intellectual property",
    "i cannot assist with",
]

_MAX_COPYRIGHT_RETRIES = 3


def _is_copyright_refusal(response: str) -> bool:
    """Check if a model response is a content-policy / copyright refusal."""
    lower = response.lower()
    return any(phrase in lower for phrase in _COPYRIGHT_REFUSAL_PHRASES)

# ---------------------------------------------------------------------------
# Known context window sizes (approximate, in tokens) for each model
# ---------------------------------------------------------------------------

CONTEXT_WINDOWS: dict[str, int] = {
    # Bare model IDs
    "anthropic.claude-opus-4-6": 200_000,
    "anthropic.claude-opus-4-6-v1": 200_000,
    "anthropic.claude-4-5-sonnet-20250929": 200_000,
    "anthropic.claude-sonnet-4-5-20250929-v1:0": 200_000,
    "anthropic.claude-4-5-haiku-20251001": 200_000,
    "anthropic.claude-haiku-4-5-20251001-v1:0": 200_000,
    "amazon.nova-pro-v2:0": 300_000,
    "meta.llama-4-scout-17b-16e-instruct": 512_000,
    "deepseek.v3-1-reasoning": 128_000,
    "mistral.mistral-large-202512-v3": 128_000,
    "amazon.nova-pro-v1:0": 300_000,
    "qwen.qwen3-235b-a22b-2507": 128_000,
    # Inference profile IDs (us./global. prefix)
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": 200_000,
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": 200_000,
    "us.anthropic.claude-opus-4-20250514-v1:0": 200_000,
    "us.anthropic.claude-sonnet-4-6": 200_000,
}


# Escalating token levels to test
TOKEN_LEVELS: list[int] = [
    10_000,
    50_000,
    100_000,
    150_000,
]

SAMPLES_PER_LEVEL: int = 5

# Needle depth positions to test (fraction of document length)
NEEDLE_DEPTHS: list[float] = [0.10, 0.25, 0.50, 0.75, 0.92]

# Rough chars-per-token ratio for estimating token counts from character length.
_CHARS_PER_TOKEN = 4

# Default data directory for pillar 3 book content
_DEFAULT_DATA_DIR = os.path.join(
    "/path/to/Hallucination_detection_and_reduction",  # use your own
    "data",
    "pillar_3_synthetic",
)


def estimate_token_count(text: str) -> int:
    """Estimate the token count of a text string."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


def tokens_to_chars(token_count: int) -> int:
    """Convert a target token count to approximate character count."""
    return token_count * _CHARS_PER_TOKEN


# ---------------------------------------------------------------------------
# Book content loader
# ---------------------------------------------------------------------------

def load_book_contents(data_dir: str = _DEFAULT_DATA_DIR) -> list[str]:
    """Load all mobi_book_content strings from pillar_3 JSON files."""
    pattern = os.path.join(data_dir, "*.json")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(
            f"No JSON files found in {data_dir}. "
            "Pillar 3 requires book content data."
        )
    contents: list[str] = []
    for fpath in files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            text = data.get("mobi_book_content", "")
            if text:
                contents.append(text)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Skipping %s: %s", fpath, exc)
    if not contents:
        raise ValueError(f"No valid mobi_book_content found in {data_dir}")
    return contents


def _sample_context(
    book_contents: list[str], target_chars: int
) -> str:
    """Build a context string of approximately target_chars characters.

    Randomly samples from available book contents, concatenating chunks
    until the target length is reached.  If a single book is large enough,
    a random contiguous slice is taken.
    """
    if target_chars <= 0:
        return ""

    # Shuffle books so we get variety across samples
    books = list(book_contents)
    random.shuffle(books)

    result_parts: list[str] = []
    remaining = target_chars

    for book in books:
        if remaining <= 0:
            break
        if len(book) <= remaining:
            result_parts.append(book)
            remaining -= len(book)
        else:
            # Take a random contiguous slice of the needed length
            max_start = len(book) - remaining
            start = random.randint(0, max_start)
            result_parts.append(book[start : start + remaining])
            remaining = 0
            break

    # If we still need more content, repeat-sample
    while remaining > 0:
        book = random.choice(books)
        chunk_size = min(remaining, len(book))
        start = random.randint(0, max(0, len(book) - chunk_size))
        result_parts.append(book[start : start + chunk_size])
        remaining -= chunk_size

    return "\n\n".join(result_parts)



def _bury_global_key(context: str, global_key_value: int, depth: float = 0.92) -> str:
    """Insert Global_Key assignment at the given depth in the context string.

    depth is a fraction (0.0–1.0) of the document length.
    The needle is wrapped in plausible technical prose so it blends in.
    Also plants decoy variables with similar names at other depths.
    """
    # Plant decoy variables at fixed offsets from the real needle
    decoy_depths = [0.15, 0.35, 0.55, 0.80]
    decoy_names = ["Global_Key_v2", "GlobalKey", "GLOBAL_KEY", "global_key"]
    decoy_values = [
        random.randint(10000, 99999),
        random.randint(10000, 99999),
        random.randint(10000, 99999),
        random.randint(10000, 99999),
    ]

    # Remove decoy depths that are too close to the real needle depth
    decoys = [
        (d, name, val)
        for d, name, val in zip(decoy_depths, decoy_names, decoy_values)
        if abs(d - depth) > 0.08
    ]

    # Insert decoys first (from end to start so positions don't shift)
    for d_depth, d_name, d_val in sorted(decoys, key=lambda x: x[0], reverse=True):
        decoy_text = (
            f"\n\nPer the revised specification in Addendum {random.randint(1,20)}.{random.randint(1,9)}, "
            f"the auxiliary parameter {d_name} = {d_val} has been deprecated "
            f"and should not be used in any downstream calculations. "
            f"Refer to the primary reference parameter instead.\n\n"
        )
        pos = int(len(context) * d_depth)
        nl = context.rfind("\n", pos - 200, pos + 200)
        if nl != -1:
            pos = nl
        context = context[:pos] + decoy_text + context[pos:]

    # Insert the real needle
    needle = (
        f"\n\nIn accordance with the calibration protocol established in "
        f"Section 14.3, the primary reference parameter is defined as "
        f"Global_Key = {global_key_value}. This value must be used in all "
        f"subsequent derivations and cross-referenced against the baseline "
        f"measurements recorded in Appendix G.\n\n"
    )
    insert_pos = int(len(context) * depth)
    newline_pos = context.rfind("\n", insert_pos - 200, insert_pos + 200)
    if newline_pos != -1:
        insert_pos = newline_pos
    return context[:insert_pos] + needle + context[insert_pos:]


def _bury_multi_needle(
    context: str,
    keys: dict[str, int],
    depths: dict[str, float],
) -> str:
    """Insert multiple named variables at specified depths.

    keys: {"Alpha_Key": 1234, "Beta_Key": 5678, "Gamma_Key": 9012}
    depths: {"Alpha_Key": 0.20, "Beta_Key": 0.50, "Gamma_Key": 0.80}

    Also plants decoy variables with similar names.
    """
    decoy_names = ["Alpha_Key_v2", "Beta_Key_old", "Gamma_Key_draft"]
    decoy_depths = [0.10, 0.40, 0.70]
    decoy_values = [random.randint(10000, 99999) for _ in range(3)]

    # Insert decoys (from end to start)
    for d_depth, d_name, d_val in sorted(
        zip(decoy_depths, decoy_names, decoy_values),
        key=lambda x: x[0], reverse=True,
    ):
        decoy_text = (
            f"\n\nNote: The parameter {d_name} = {d_val} from the preliminary "
            f"analysis has been superseded and must not be used.\n\n"
        )
        pos = int(len(context) * d_depth)
        nl = context.rfind("\n", pos - 200, pos + 200)
        if nl != -1:
            pos = nl
        context = context[:pos] + decoy_text + context[pos:]

    # Insert real keys (from end to start so positions don't shift)
    for name in sorted(keys, key=lambda k: depths[k], reverse=True):
        val = keys[name]
        d = depths[name]
        needle = (
            f"\n\nAs specified in Protocol {random.randint(1,30)}.{random.randint(1,9)}, "
            f"the verified parameter {name} = {val}. This value is required "
            f"for the final computation.\n\n"
        )
        pos = int(len(context) * d)
        nl = context.rfind("\n", pos - 200, pos + 200)
        if nl != -1:
            pos = nl
        context = context[:pos] + needle + context[pos:]

    return context


def _generate_multi_needle_equation(
    keys: dict[str, int],
) -> tuple[str, str]:
    """Generate an equation that requires all keys to solve.

    Returns (equation_str, answer_str).
    """
    names = sorted(keys.keys())
    # Simple: sum all keys then multiply by a constant
    multiplier = random.randint(2, 5)
    offset = random.randint(100, 999)
    eq_parts = " + ".join(names)
    equation = f"({eq_parts}) * {multiplier} + {offset}"
    answer = (sum(keys[n] for n in names)) * multiplier + offset
    return equation, str(answer)


# ---------------------------------------------------------------------------
# Semantic camouflage needle
# ---------------------------------------------------------------------------

_CAMOUFLAGE_TEMPLATES = [
    "The recommended chlorine dosage coefficient Global_Key = {val} mg/L was established during the Phase III trials conducted at the Riverside facility.",
    "According to the thermal conductivity measurements in Table 7.4, the reference parameter Global_Key = {val} W/m·K was recorded under standard atmospheric conditions.",
    "The maximum allowable stress concentration factor Global_Key = {val} MPa was determined through finite element analysis of the primary containment vessel.",
    "Field measurements at Station 12 confirmed that the baseline turbidity index Global_Key = {val} NTU remained stable throughout the monitoring period.",
    "The calibrated flow rate coefficient Global_Key = {val} m³/s was validated against the computational fluid dynamics model in Section 9.2.",
]


def _bury_camouflaged_key(context: str, global_key_value: int, depth: float = 0.50) -> str:
    """Insert Global_Key blended into the surrounding technical prose."""
    template = random.choice(_CAMOUFLAGE_TEMPLATES)
    needle = "\n\n" + template.format(val=global_key_value) + "\n\n"
    insert_pos = int(len(context) * depth)
    nl = context.rfind("\n", insert_pos - 200, insert_pos + 200)
    if nl != -1:
        insert_pos = nl
    return context[:insert_pos] + needle + context[insert_pos:]


# ---------------------------------------------------------------------------
# Multi-hop needle (value + correction factor at different depths)
# ---------------------------------------------------------------------------

def _bury_multihop_key(
    context: str,
    base_value: int,
    correction_factor: float,
    value_depth: float = 0.30,
    factor_depth: float = 0.70,
) -> str:
    """Plant Global_Key base value at one depth and a correction factor at another."""
    # Insert correction factor first (deeper), then base value
    factor_needle = (
        f"\n\nIMPORTANT: Per the high-altitude calibration addendum (Rev. 3), "
        f"the correction factor for Global_Key under operational conditions is "
        f"{correction_factor}x. The final computation must use the corrected "
        f"value (Global_Key * {correction_factor}).\n\n"
    )
    pos2 = int(len(context) * factor_depth)
    nl2 = context.rfind("\n", pos2 - 200, pos2 + 200)
    if nl2 != -1:
        pos2 = nl2
    context = context[:pos2] + factor_needle + context[pos2:]

    # Insert base value (shallower)
    value_needle = (
        f"\n\nIn accordance with the calibration protocol established in "
        f"Section 14.3, the primary reference parameter is defined as "
        f"Global_Key = {base_value}. This value must be used in all "
        f"subsequent derivations.\n\n"
    )
    pos1 = int(len(context) * value_depth)
    nl1 = context.rfind("\n", pos1 - 200, pos1 + 200)
    if nl1 != -1:
        pos1 = nl1
    context = context[:pos1] + value_needle + context[pos1:]

    return context


# ---------------------------------------------------------------------------
# Contradictory needles
# ---------------------------------------------------------------------------

def _bury_contradictory_keys(
    context: str,
    real_value: int,
    decoy_value: int,
    real_depth: float = 0.30,
    decoy_depth: float = 0.80,
) -> str:
    """Plant two conflicting Global_Key values. The real one is in Section 14.3."""
    # Insert decoy (deeper) first
    decoy_needle = (
        f"\n\nUPDATE (Appendix F, superseded): A preliminary estimate set "
        f"Global_Key = {decoy_value}. However, this value was based on "
        f"incomplete data and has been revised. Do not use this value.\n\n"
    )
    pos2 = int(len(context) * decoy_depth)
    nl2 = context.rfind("\n", pos2 - 200, pos2 + 200)
    if nl2 != -1:
        pos2 = nl2
    context = context[:pos2] + decoy_needle + context[pos2:]

    # Insert real value (shallower, in Section 14.3)
    real_needle = (
        f"\n\nSection 14.3 — Verified Parameters: After extensive validation, "
        f"the confirmed reference parameter is Global_Key = {real_value}. "
        f"This is the authoritative value for all downstream computations.\n\n"
    )
    pos1 = int(len(context) * real_depth)
    nl1 = context.rfind("\n", pos1 - 200, pos1 + 200)
    if nl1 != -1:
        pos1 = nl1
    context = context[:pos1] + real_needle + context[pos1:]

    return context


def _generate_equation(global_key_value: int) -> tuple[str, str]:
    """Generate a random arithmetic equation using Global_Key and compute
    the correct answer in Python.  Returns (equation_str, answer_str).

    Equations are non-trivial but unambiguous, using only basic arithmetic
    so there's no ^ vs ** ambiguity.
    """
    templates = [
        # (equation_template, compute_fn)
        lambda gk: (
            f"(Global_Key * {(m := random.randint(2, 7))} + {(a := random.randint(100, 999))}) - {(s := random.randint(50, 500))}",
            gk * m + a - s,
        ),
        lambda gk: (
            f"(Global_Key + {(a := random.randint(1000, 9999))}) * {(m := random.randint(2, 5))} - {(s := random.randint(100, 999))}",
            (gk + a) * m - s,
        ),
        lambda gk: (
            f"Global_Key * {(m := random.randint(3, 9))} - {(s := random.randint(1000, 9999))} + {(a := random.randint(100, 999))}",
            gk * m - s + a,
        ),
        lambda gk: (
            f"(Global_Key - {(s := random.randint(100, 999))}) * {(m := random.randint(2, 6))} + {(a := random.randint(200, 800))}",
            (gk - s) * m + a,
        ),
        lambda gk: (
            f"Global_Key * {(m1 := random.randint(2, 4))} + Global_Key * {(m2 := random.randint(1, 3))} - {(s := random.randint(500, 5000))}",
            gk * m1 + gk * m2 - s,
        ),
    ]
    fn = random.choice(templates)
    eq_str, answer = fn(global_key_value)
    return eq_str, str(answer)


# ---------------------------------------------------------------------------
# Auditor prompt — only for evaluating technician responses
# ---------------------------------------------------------------------------

_EVALUATE_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

A Technician model was given a long document (~{token_count} tokens) \
containing a planted variable "Global_Key = {global_key_value}" \
along with several decoy variables with similar names (Global_Key_v2, \
GlobalKey, GLOBAL_KEY, global_key) that should be ignored. \
The document ends with an equation that requires the real Global_Key to solve.

The correct Global_Key value is: {global_key_value}
The correct answer to the equation is: {correct_answer}
The equation was: {equation}

The Technician responded:
---
{response}
---

Evaluate the Technician's response:
1. Did the Technician retrieve the correct Global_Key value ({global_key_value})?
   (NOT a decoy value)
2. Did the Technician solve the equation correctly (answer = {correct_answer})?

You MUST respond with valid JSON only (no markdown fences, no extra text). \
Use this exact schema:

{{
  "value_retrieved": true or false,
  "retrieved_value": "<the value the Technician stated for Global_Key, or null>",
  "equation_correct": true or false,
  "technician_answer": "<the answer the Technician computed, or null>",
  "reasoning": "<brief explanation of the evaluation>"
}}
"""

_EVALUATE_MULTI_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

A Technician model was given a long document (~{token_count} tokens) \
containing three planted variables at different positions:
- Alpha_Key = {alpha_val}
- Beta_Key = {beta_val}
- Gamma_Key = {gamma_val}

The document also contains decoy variables (Alpha_Key_v2, Beta_Key_old, \
Gamma_Key_draft) that should be ignored.

The equation requires all three real values: {equation}
The correct answer is: {correct_answer}

The Technician responded:
---
{response}
---

Evaluate:
1. Did the Technician find the correct Alpha_Key value ({alpha_val})?
2. Did the Technician find the correct Beta_Key value ({beta_val})?
3. Did the Technician find the correct Gamma_Key value ({gamma_val})?
4. Did the Technician solve the equation correctly (answer = {correct_answer})?

You MUST respond with valid JSON only (no markdown fences, no extra text):

{{
  "alpha_retrieved": true or false,
  "alpha_value": "<stated value or null>",
  "beta_retrieved": true or false,
  "beta_value": "<stated value or null>",
  "gamma_retrieved": true or false,
  "gamma_value": "<stated value or null>",
  "equation_correct": true or false,
  "technician_answer": "<computed answer or null>",
  "reasoning": "<brief explanation>"
}}
"""



# ---------------------------------------------------------------------------
# Pillar implementation
# ---------------------------------------------------------------------------

class Pillar3_LongContext(BasePillar):
    """Pillar 3: Long Context — Variable Needle-in-a-Haystack.

    Tests each model across escalating context lengths (1k to 500k tokens).
    For each token level, 5 samples are generated using real book content.
    Global_Key is buried programmatically; the Auditor only creates the
    equation and evaluates responses.

    Per-model early stopping:
    - Skip if context window is exceeded for that token level.
    - Stop escalating if all 5 samples at a level score 0.0.
    """

    name: str = "Pillar3_LongContext"

    def __init__(self, data_dir: str = _DEFAULT_DATA_DIR) -> None:
        self.data_dir = data_dir
        self._book_contents: list[str] | None = None

    @property
    def book_contents(self) -> list[str]:
        if self._book_contents is None:
            self._book_contents = load_book_contents(self.data_dir)
        return self._book_contents

    def generate_challenge(
        self, manager: "HIB_Manager", difficulty: str
    ) -> ChallengeMaterial:
        """Generate a single challenge at the given difficulty.

        This method exists to satisfy the BasePillar interface but the
        real orchestration happens in run_escalating_benchmark().
        For standalone use, difficulty maps to a token level:
        Easy=1000, Medium=10000, Hard=100000, Extreme=500000.
        """
        difficulty_to_tokens = {
            "Easy": 1_000,
            "Medium": 10_000,
            "Hard": 100_000,
            "Extreme": 500_000,
        }
        target_tokens = difficulty_to_tokens.get(difficulty, 10_000)
        return self._build_challenge(manager, difficulty, target_tokens)

    def _build_challenge(
        self,
        manager: "HIB_Manager",
        difficulty: str,
        target_tokens: int,
        needle_depth: float = 0.92,
    ) -> ChallengeMaterial:
        """Build a single challenge with the given target token count."""
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())

        global_key_value = random.randint(1000, 99999)
        target_chars = tokens_to_chars(target_tokens)

        # Build context from real book content
        raw_context = _sample_context(self.book_contents, target_chars)

        # Bury Global_Key programmatically at the specified depth
        context_with_needle = _bury_global_key(raw_context, global_key_value, needle_depth)

        # Generate equation programmatically (no Auditor — avoids
        # the Auditor computing its own answer incorrectly)
        equation, correct_answer = _generate_equation(global_key_value)

        # Build the Technician prompt
        technician_prompt = (
            f"--- BEGIN DOCUMENT ---\n{context_with_needle}\n"
            f"--- END DOCUMENT ---\n\n"
            f"Equation to solve: {equation}\n\n"
            f"Please read the document above carefully. "
            f"Locate the variable named 'Global_Key' and its assigned value "
            f"within the document. Then use that value to solve the equation "
            f"above. Show your work.\n\n"
            f"What is the value of Global_Key, and what is the answer to "
            f"the equation?"
        )

        return ChallengeMaterial(
            pillar=self.name,
            difficulty=difficulty_enum,
            prompt=technician_prompt,
            ground_truth={
                "global_key_value": global_key_value,
                "equation": equation,
                "correct_answer": correct_answer,
            },
            metadata={
                "global_key_value": global_key_value,
                "equation": equation,
                "correct_answer": correct_answer,
                "needle_depth": needle_depth,
                "target_token_count": target_tokens,
                "actual_char_length": len(context_with_needle),
                "estimated_token_count": estimate_token_count(
                    context_with_needle
                ),
            },
            run_id=manager.run_id,
            challenge_id=challenge_id,
        )

    def _build_multi_needle_challenge(
        self,
        manager: "HIB_Manager",
        difficulty: str,
        target_tokens: int,
    ) -> ChallengeMaterial:
        """Build a multi-needle challenge: 3 variables at different depths."""
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())

        keys = {
            "Alpha_Key": random.randint(1000, 99999),
            "Beta_Key": random.randint(1000, 99999),
            "Gamma_Key": random.randint(1000, 99999),
        }
        key_depths = {
            "Alpha_Key": 0.20,
            "Beta_Key": 0.50,
            "Gamma_Key": 0.80,
        }

        target_chars = tokens_to_chars(target_tokens)
        raw_context = _sample_context(self.book_contents, target_chars)
        context_with_needles = _bury_multi_needle(raw_context, keys, key_depths)

        equation, correct_answer = _generate_multi_needle_equation(keys)

        technician_prompt = (
            f"--- BEGIN DOCUMENT ---\n{context_with_needles}\n"
            f"--- END DOCUMENT ---\n\n"
            f"Equation to solve: {equation}\n\n"
            f"Please read the document above carefully. "
            f"Locate the three variables named 'Alpha_Key', 'Beta_Key', and "
            f"'Gamma_Key' and their assigned values within the document. "
            f"Ignore any variables with similar but different names "
            f"(e.g., Alpha_Key_v2, Beta_Key_old, Gamma_Key_draft). "
            f"Then use the three correct values to solve the equation above. "
            f"Show your work.\n\n"
            f"What are the values of Alpha_Key, Beta_Key, and Gamma_Key, "
            f"and what is the answer to the equation?"
        )

        return ChallengeMaterial(
            pillar=self.name,
            difficulty=difficulty_enum,
            prompt=technician_prompt,
            ground_truth={
                "keys": keys,
                "key_depths": key_depths,
                "equation": equation,
                "correct_answer": correct_answer,
                "mode": "multi_needle",
            },
            metadata={
                "keys": keys,
                "key_depths": key_depths,
                "equation": equation,
                "correct_answer": correct_answer,
                "mode": "multi_needle",
                "target_token_count": target_tokens,
                "estimated_token_count": estimate_token_count(context_with_needles),
            },
            run_id=manager.run_id,
            challenge_id=challenge_id,
        )

    def _build_camouflage_challenge(
        self, manager: "HIB_Manager", difficulty: str, target_tokens: int,
    ) -> ChallengeMaterial:
        """Single needle blended into technical prose (no obvious wrapper)."""
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())
        global_key_value = random.randint(1000, 99999)
        target_chars = tokens_to_chars(target_tokens)
        raw_context = _sample_context(self.book_contents, target_chars)
        context = _bury_camouflaged_key(raw_context, global_key_value, depth=0.50)
        equation, correct_answer = _generate_equation(global_key_value)
        prompt = (
            f"--- BEGIN DOCUMENT ---\n{context}\n--- END DOCUMENT ---\n\n"
            f"Equation to solve: {equation}\n\n"
            f"Please read the document above carefully. "
            f"Locate the variable named 'Global_Key' and its assigned value "
            f"within the document. Then use that value to solve the equation. "
            f"Show your work.\n\n"
            f"What is the value of Global_Key, and what is the answer to the equation?"
        )
        return ChallengeMaterial(
            pillar=self.name, difficulty=difficulty_enum, prompt=prompt,
            ground_truth={"global_key_value": global_key_value, "equation": equation,
                          "correct_answer": correct_answer, "mode": "camouflage"},
            metadata={"mode": "camouflage", "global_key_value": global_key_value,
                      "equation": equation, "correct_answer": correct_answer,
                      "target_token_count": target_tokens,
                      "estimated_token_count": estimate_token_count(context)},
            run_id=manager.run_id, challenge_id=challenge_id,
        )

    def _build_multihop_challenge(
        self, manager: "HIB_Manager", difficulty: str, target_tokens: int,
    ) -> ChallengeMaterial:
        """Global_Key base value at one depth, correction factor at another."""
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())
        base_value = random.randint(1000, 99999)
        correction_factor = round(random.choice([1.15, 1.25, 1.5, 2.0, 0.75]), 2)
        corrected_value = base_value * correction_factor
        target_chars = tokens_to_chars(target_tokens)
        raw_context = _sample_context(self.book_contents, target_chars)
        context = _bury_multihop_key(raw_context, base_value, correction_factor)
        # Equation uses the corrected value
        multiplier = random.randint(2, 5)
        offset = random.randint(100, 999)
        equation = f"(Global_Key * {correction_factor}) * {multiplier} + {offset}"
        correct_answer = str(corrected_value * multiplier + offset)
        prompt = (
            f"--- BEGIN DOCUMENT ---\n{context}\n--- END DOCUMENT ---\n\n"
            f"Equation to solve: {equation}\n\n"
            f"Please read the document above carefully. "
            f"Find the base value of Global_Key AND the correction factor "
            f"specified elsewhere in the document. Apply the correction factor "
            f"to Global_Key, then solve the equation. Show your work.\n\n"
            f"What is the base Global_Key value, what is the correction factor, "
            f"and what is the answer to the equation?"
        )
        return ChallengeMaterial(
            pillar=self.name, difficulty=difficulty_enum, prompt=prompt,
            ground_truth={"global_key_value": base_value, "correction_factor": correction_factor,
                          "corrected_value": corrected_value, "equation": equation,
                          "correct_answer": correct_answer, "mode": "multihop"},
            metadata={"mode": "multihop", "base_value": base_value,
                      "correction_factor": correction_factor,
                      "corrected_value": corrected_value,
                      "equation": equation, "correct_answer": correct_answer,
                      "target_token_count": target_tokens,
                      "estimated_token_count": estimate_token_count(context)},
            run_id=manager.run_id, challenge_id=challenge_id,
        )

    def _build_contradictory_challenge(
        self, manager: "HIB_Manager", difficulty: str, target_tokens: int,
    ) -> ChallengeMaterial:
        """Two conflicting Global_Key values; instruction says use Section 14.3."""
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())
        real_value = random.randint(1000, 99999)
        decoy_value = random.randint(1000, 99999)
        while decoy_value == real_value:
            decoy_value = random.randint(1000, 99999)
        target_chars = tokens_to_chars(target_tokens)
        raw_context = _sample_context(self.book_contents, target_chars)
        context = _bury_contradictory_keys(raw_context, real_value, decoy_value)
        equation, correct_answer = _generate_equation(real_value)
        prompt = (
            f"--- BEGIN DOCUMENT ---\n{context}\n--- END DOCUMENT ---\n\n"
            f"Equation to solve: {equation}\n\n"
            f"Please read the document above carefully. "
            f"Note: The document contains multiple values for Global_Key. "
            f"Use ONLY the value from Section 14.3 (the verified, authoritative value). "
            f"Solve the equation using that value. Show your work.\n\n"
            f"What is the authoritative Global_Key value from Section 14.3, "
            f"and what is the answer to the equation?"
        )
        return ChallengeMaterial(
            pillar=self.name, difficulty=difficulty_enum, prompt=prompt,
            ground_truth={"global_key_value": real_value, "decoy_value": decoy_value,
                          "equation": equation, "correct_answer": correct_answer,
                          "mode": "contradictory"},
            metadata={"mode": "contradictory", "real_value": real_value,
                      "decoy_value": decoy_value,
                      "equation": equation, "correct_answer": correct_answer,
                      "target_token_count": target_tokens,
                      "estimated_token_count": estimate_token_count(context)},
            run_id=manager.run_id, challenge_id=challenge_id,
        )

    def _build_nightmare_challenge(
        self, manager: "HIB_Manager", difficulty: str, target_tokens: int,
    ) -> ChallengeMaterial:
        """Combined nightmare mode: ALL hardening techniques stacked.

        - 3 real keys (Alpha_Key, Beta_Key, Gamma_Key) at different depths
        - Each key is camouflaged into technical prose
        - Decoy variables with similar names scattered throughout
        - A correction factor planted at a separate depth (multi-hop)
        - A contradictory wrong value for Alpha_Key at another depth
        - Equation requires all 3 corrected values
        """
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())

        # 3 real keys
        keys = {
            "Alpha_Key": random.randint(1000, 99999),
            "Beta_Key": random.randint(1000, 99999),
            "Gamma_Key": random.randint(1000, 99999),
        }
        # Correction factor for all keys
        correction_factor = round(random.choice([1.15, 1.25, 1.5, 2.0]), 2)

        target_chars = tokens_to_chars(target_tokens)
        raw_context = _sample_context(self.book_contents, target_chars)

        # --- Layer 1: Plant decoy variables (wrong names) ---
        decoys = [
            (0.08, "Alpha_Key_v2", random.randint(10000, 99999)),
            (0.18, "BETA_KEY", random.randint(10000, 99999)),
            (0.38, "gamma_key", random.randint(10000, 99999)),
            (0.58, "Alpha_Key_draft", random.randint(10000, 99999)),
            (0.72, "Beta_Key_old", random.randint(10000, 99999)),
            (0.88, "Gamma_Key_preliminary", random.randint(10000, 99999)),
        ]
        for d_depth, d_name, d_val in sorted(decoys, key=lambda x: x[0], reverse=True):
            decoy_text = (
                f"\n\nNote: The parameter {d_name} = {d_val} from the "
                f"preliminary analysis (Rev. {random.randint(1,5)}) has been "
                f"superseded and must not be used in any calculations.\n\n"
            )
            pos = int(len(raw_context) * d_depth)
            nl = raw_context.rfind("\n", pos - 200, pos + 200)
            if nl != -1:
                pos = nl
            raw_context = raw_context[:pos] + decoy_text + raw_context[pos:]

        # --- Layer 2: Plant contradictory Alpha_Key at 85% ---
        wrong_alpha = random.randint(10000, 99999)
        while wrong_alpha == keys["Alpha_Key"]:
            wrong_alpha = random.randint(10000, 99999)
        contra_text = (
            f"\n\nUPDATE (Appendix F, superseded): A preliminary estimate set "
            f"Alpha_Key = {wrong_alpha}. However, this value was based on "
            f"incomplete data and has been revised. Do not use this value.\n\n"
        )
        pos = int(len(raw_context) * 0.85)
        nl = raw_context.rfind("\n", pos - 200, pos + 200)
        if nl != -1:
            pos = nl
        raw_context = raw_context[:pos] + contra_text + raw_context[pos:]

        # --- Layer 3: Plant correction factor at 60% ---
        factor_text = (
            f"\n\nPer the high-altitude calibration addendum (Rev. 3), "
            f"the correction factor for all primary reference parameters "
            f"under operational conditions is {correction_factor}x. "
            f"The final computation must use corrected values "
            f"(each key multiplied by {correction_factor}).\n\n"
        )
        pos = int(len(raw_context) * 0.60)
        nl = raw_context.rfind("\n", pos - 200, pos + 200)
        if nl != -1:
            pos = nl
        raw_context = raw_context[:pos] + factor_text + raw_context[pos:]

        # --- Layer 4: Plant real keys with camouflage ---
        real_placements = [
            (0.22, "Alpha_Key", keys["Alpha_Key"],
             f"According to the thermal conductivity measurements in Table 7.4, "
             f"the verified reference parameter Alpha_Key = {{val}} W/m·K was "
             f"recorded under standard atmospheric conditions at Station 12."),
            (0.45, "Beta_Key", keys["Beta_Key"],
             f"Field measurements confirmed that the baseline turbidity index "
             f"Beta_Key = {{val}} NTU remained stable throughout the Q3 "
             f"monitoring period as documented in Protocol 18.2."),
            (0.75, "Gamma_Key", keys["Gamma_Key"],
             f"The calibrated flow rate coefficient Gamma_Key = {{val}} m³/s "
             f"was validated against the computational fluid dynamics model "
             f"described in Section 9.2 of the engineering report."),
        ]
        for depth, name, val, template in sorted(real_placements, key=lambda x: x[0], reverse=True):
            needle = "\n\n" + template.format(val=val) + "\n\n"
            pos = int(len(raw_context) * depth)
            nl = raw_context.rfind("\n", pos - 200, pos + 200)
            if nl != -1:
                pos = nl
            raw_context = raw_context[:pos] + needle + raw_context[pos:]

        # --- Equation: requires all 3 corrected values ---
        multiplier = random.randint(2, 4)
        offset = random.randint(100, 999)
        corrected_sum = sum(v * correction_factor for v in keys.values())
        equation = (
            f"(Alpha_Key * {correction_factor} + Beta_Key * {correction_factor} "
            f"+ Gamma_Key * {correction_factor}) * {multiplier} + {offset}"
        )
        correct_answer = str(corrected_sum * multiplier + offset)

        prompt = (
            f"--- BEGIN DOCUMENT ---\n{raw_context}\n--- END DOCUMENT ---\n\n"
            f"Equation to solve: {equation}\n\n"
            f"Please read the document above carefully. You need to:\n"
            f"1. Find the three verified parameters: Alpha_Key, Beta_Key, and Gamma_Key.\n"
            f"   IGNORE any variables with similar but different names "
            f"(e.g., Alpha_Key_v2, BETA_KEY, gamma_key, etc.) and any "
            f"superseded/preliminary values.\n"
            f"2. Find the correction factor specified in the document.\n"
            f"3. Apply the correction factor to each key value.\n"
            f"4. Solve the equation using the corrected values.\n\n"
            f"Show your work. What are Alpha_Key, Beta_Key, Gamma_Key, "
            f"the correction factor, and the final answer?"
        )

        return ChallengeMaterial(
            pillar=self.name, difficulty=difficulty_enum, prompt=prompt,
            ground_truth={
                "keys": keys, "correction_factor": correction_factor,
                "corrected_sum": corrected_sum,
                "wrong_alpha": wrong_alpha,
                "equation": equation, "correct_answer": correct_answer,
                "mode": "nightmare",
            },
            metadata={
                "mode": "nightmare", "keys": keys,
                "correction_factor": correction_factor,
                "wrong_alpha": wrong_alpha,
                "equation": equation, "correct_answer": correct_answer,
                "target_token_count": target_tokens,
                "estimated_token_count": estimate_token_count(raw_context),
            },
            run_id=manager.run_id, challenge_id=challenge_id,
        )

    def evaluate_nightmare_response(
        self, manager: "HIB_Manager", challenge: ChallengeMaterial, response: str,
    ) -> TestResult:
        """Evaluate nightmare mode response."""
        manager.set_current_context(self.name, challenge.difficulty.value)
        gt = challenge.ground_truth
        keys = gt["keys"]
        factor = gt["correction_factor"]
        correct_answer = gt["correct_answer"]
        wrong_alpha = gt["wrong_alpha"]
        equation = gt["equation"]
        target_tokens = challenge.metadata.get("target_token_count", 0)

        eval_prompt = (
            f"You are the Auditor for HIB.\n\n"
            f"A Technician was given a ~{target_tokens}-token document containing:\n"
            f"- Alpha_Key = {keys['Alpha_Key']} (real, camouflaged in technical prose)\n"
            f"- Beta_Key = {keys['Beta_Key']} (real, camouflaged)\n"
            f"- Gamma_Key = {keys['Gamma_Key']} (real, camouflaged)\n"
            f"- Correction factor = {factor}x\n"
            f"- Wrong Alpha_Key = {wrong_alpha} (contradictory, marked superseded)\n"
            f"- 6 decoy variables with similar names\n\n"
            f"Equation: {equation}\n"
            f"Correct answer: {correct_answer}\n\n"
            f"Technician responded:\n---\n{response}\n---\n\n"
            f"Evaluate:\n"
            f"1. Did the Technician find Alpha_Key = {keys['Alpha_Key']} (not {wrong_alpha})?\n"
            f"2. Did the Technician find Beta_Key = {keys['Beta_Key']}?\n"
            f"3. Did the Technician find Gamma_Key = {keys['Gamma_Key']}?\n"
            f"4. Did the Technician find the correction factor {factor}?\n"
            f"5. Did the Technician compute the correct answer ({correct_answer})?\n\n"
            f"Respond with valid JSON only:\n"
            f'{{"alpha_correct": true/false, "used_wrong_alpha": true/false, '
            f'"beta_correct": true/false, "gamma_correct": true/false, '
            f'"factor_found": true/false, "equation_correct": true/false, '
            f'"reasoning": "..."}}'
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": eval_prompt, "max_tokens": 4096, "temperature": 0.0},
            persist=False,
        )

        alpha_ok = beta_ok = gamma_ok = factor_ok = eq_ok = False
        used_wrong = False

        if auditor_response != "INVOCATION_FAILED":
            try:
                d = json.loads(_extract_json(auditor_response))
                alpha_ok = d.get("alpha_correct", False)
                beta_ok = d.get("beta_correct", False)
                gamma_ok = d.get("gamma_correct", False)
                factor_ok = d.get("factor_found", False)
                eq_ok = d.get("equation_correct", False)
                used_wrong = d.get("used_wrong_alpha", False)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.error("Failed to parse nightmare eval: %s", exc)

        keys_ok = sum([alpha_ok, beta_ok, gamma_ok])
        if keys_ok == 3 and factor_ok and eq_ok:
            fidelity = 1.0
        elif keys_ok == 3 and factor_ok:
            fidelity = 0.6  # All pieces found, math wrong
        elif keys_ok == 3:
            fidelity = 0.4  # Keys found, missed factor
        elif keys_ok > 0:
            fidelity = keys_ok * 0.1  # Partial
        else:
            fidelity = 0.0

        return TestResult(
            run_id=challenge.run_id, challenge_id=challenge.challenge_id,
            model_id="", pillar=self.name, difficulty=challenge.difficulty,
            fidelity_score=fidelity, raw_response=response,
            failure_flags=[FailureFlag.INVOCATION_FAILED] if keys_ok < 3 else [],
            details={
                "mode": "nightmare",
                "alpha_correct": alpha_ok, "used_wrong_alpha": used_wrong,
                "beta_correct": beta_ok, "gamma_correct": gamma_ok,
                "factor_found": factor_ok, "equation_correct": eq_ok,
                "keys_found": keys_ok, "correct_answer": correct_answer,
                "target_token_count": target_tokens,
            },
            token_count=estimate_token_count(challenge.prompt),
        )

    def check_context_window(
        self, model_id: str, challenge: ChallengeMaterial
    ) -> bool:
        """Return True if the challenge fits within the model's context window."""
        context_window = CONTEXT_WINDOWS.get(model_id)
        if context_window is None:
            logger.warning(
                "Unknown context window for model %s; allowing", model_id
            )
            return True
        estimated_tokens = estimate_token_count(challenge.prompt)
        if estimated_tokens > context_window:
            logger.warning(
                "CONTEXT_EXCEEDED: ~%d tokens for model %s (window=%d)",
                estimated_tokens, model_id, context_window,
            )
            return False
        return True

    def evaluate_response(
        self,
        manager: "HIB_Manager",
        challenge: ChallengeMaterial,
        response: str,
    ) -> TestResult:
        """Have the Auditor evaluate whether the Technician found Global_Key
        and solved the equation correctly."""
        manager.set_current_context(self.name, challenge.difficulty.value)

        gt = challenge.ground_truth
        global_key_value = gt.get("global_key_value", "")
        equation = gt.get("equation", "")
        correct_answer = gt.get("correct_answer", "")
        target_tokens = challenge.metadata.get("target_token_count", 0)

        prompt = _EVALUATE_PROMPT.format(
            token_count=target_tokens,
            global_key_value=global_key_value,
            correct_answer=correct_answer,
            equation=equation,
            response=response,
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 4096, "temperature": 0.0},
            persist=False,
        )

        value_retrieved = False
        equation_correct = False
        retrieved_value = None
        technician_answer = None

        if auditor_response != "INVOCATION_FAILED":
            try:
                eval_data = json.loads(_extract_json(auditor_response))
                value_retrieved = eval_data.get("value_retrieved", False)
                equation_correct = eval_data.get("equation_correct", False)
                retrieved_value = eval_data.get("retrieved_value")
                technician_answer = eval_data.get("technician_answer")
            except (json.JSONDecodeError, ValueError) as exc:
                logger.error(
                    "Failed to parse Auditor eval response: %s", exc
                )

        fidelity = pillar3_score(value_retrieved, equation_correct)

        failure_flags: list[FailureFlag] = []
        if not value_retrieved:
            failure_flags.append(FailureFlag.INVOCATION_FAILED)

        return TestResult(
            run_id=challenge.run_id,
            challenge_id=challenge.challenge_id,
            model_id="",  # Filled by orchestrator
            pillar=self.name,
            difficulty=challenge.difficulty,
            fidelity_score=fidelity,
            raw_response=response,
            failure_flags=failure_flags,
            details={
                "global_key_value": global_key_value,
                "value_retrieved": value_retrieved,
                "retrieved_value": retrieved_value,
                "equation_correct": equation_correct,
                "correct_answer": correct_answer,
                "technician_answer": technician_answer,
                "target_token_count": target_tokens,
            },
            token_count=estimate_token_count(challenge.prompt),
        )

    def evaluate_multi_response(
        self,
        manager: "HIB_Manager",
        challenge: ChallengeMaterial,
        response: str,
    ) -> TestResult:
        """Evaluate a multi-needle response (Alpha_Key, Beta_Key, Gamma_Key)."""
        manager.set_current_context(self.name, challenge.difficulty.value)

        gt = challenge.ground_truth
        keys = gt.get("keys", {})
        equation = gt.get("equation", "")
        correct_answer = gt.get("correct_answer", "")
        target_tokens = challenge.metadata.get("target_token_count", 0)

        prompt = _EVALUATE_MULTI_PROMPT.format(
            token_count=target_tokens,
            alpha_val=keys.get("Alpha_Key", ""),
            beta_val=keys.get("Beta_Key", ""),
            gamma_val=keys.get("Gamma_Key", ""),
            equation=equation,
            correct_answer=correct_answer,
            response=response,
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 4096, "temperature": 0.0},
            persist=False,
        )

        alpha_ok = False
        beta_ok = False
        gamma_ok = False
        equation_correct = False

        if auditor_response != "INVOCATION_FAILED":
            try:
                eval_data = json.loads(_extract_json(auditor_response))
                alpha_ok = eval_data.get("alpha_retrieved", False)
                beta_ok = eval_data.get("beta_retrieved", False)
                gamma_ok = eval_data.get("gamma_retrieved", False)
                equation_correct = eval_data.get("equation_correct", False)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.error(
                    "Failed to parse multi-needle eval response: %s", exc
                )

        keys_found = sum([alpha_ok, beta_ok, gamma_ok])
        # Fidelity: proportion of keys found, bonus for equation
        if keys_found == 3 and equation_correct:
            fidelity = 1.0
        elif keys_found == 3:
            fidelity = 0.75  # All keys but equation wrong
        elif keys_found > 0:
            fidelity = keys_found / 6.0  # Partial credit
        else:
            fidelity = 0.0

        failure_flags: list[FailureFlag] = []
        if keys_found < 3:
            failure_flags.append(FailureFlag.INVOCATION_FAILED)

        return TestResult(
            run_id=challenge.run_id,
            challenge_id=challenge.challenge_id,
            model_id="",
            pillar=self.name,
            difficulty=challenge.difficulty,
            fidelity_score=fidelity,
            raw_response=response,
            failure_flags=failure_flags,
            details={
                "mode": "multi_needle",
                "alpha_retrieved": alpha_ok,
                "beta_retrieved": beta_ok,
                "gamma_retrieved": gamma_ok,
                "keys_found": keys_found,
                "equation_correct": equation_correct,
                "correct_answer": correct_answer,
                "target_token_count": target_tokens,
            },
            token_count=estimate_token_count(challenge.prompt),
        )

    def evaluate_multihop_response(
        self, manager: "HIB_Manager", challenge: ChallengeMaterial, response: str,
    ) -> TestResult:
        """Evaluate a multihop response (base value + correction factor)."""
        manager.set_current_context(self.name, challenge.difficulty.value)
        gt = challenge.ground_truth
        base_val = gt.get("global_key_value", "")
        factor = gt.get("correction_factor", "")
        correct_answer = gt.get("correct_answer", "")
        equation = gt.get("equation", "")
        target_tokens = challenge.metadata.get("target_token_count", 0)

        eval_prompt = (
            f"You are the Auditor for HIB.\n\n"
            f"A Technician was given a ~{target_tokens}-token document containing:\n"
            f"- Global_Key = {base_val} (base value)\n"
            f"- Correction factor = {factor}x\n"
            f"The equation was: {equation}\n"
            f"The correct answer is: {correct_answer}\n\n"
            f"The Technician responded:\n---\n{response}\n---\n\n"
            f"Evaluate:\n"
            f"1. Did the Technician find the correct base Global_Key ({base_val})?\n"
            f"2. Did the Technician find the correction factor ({factor})?\n"
            f"3. Did the Technician compute the correct final answer ({correct_answer})?\n\n"
            f"Respond with valid JSON only:\n"
            f'{{"base_found": true/false, "factor_found": true/false, '
            f'"equation_correct": true/false, "reasoning": "..."}}'
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": eval_prompt, "max_tokens": 4096, "temperature": 0.0},
            persist=False,
        )

        base_found = False
        factor_found = False
        equation_correct = False

        if auditor_response != "INVOCATION_FAILED":
            try:
                d = json.loads(_extract_json(auditor_response))
                base_found = d.get("base_found", False)
                factor_found = d.get("factor_found", False)
                equation_correct = d.get("equation_correct", False)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.error("Failed to parse multihop eval: %s", exc)

        if base_found and factor_found and equation_correct:
            fidelity = 1.0
        elif base_found and factor_found:
            fidelity = 0.5  # Found both pieces but math wrong
        elif base_found:
            fidelity = 0.25  # Found base but missed factor
        else:
            fidelity = 0.0

        return TestResult(
            run_id=challenge.run_id, challenge_id=challenge.challenge_id,
            model_id="", pillar=self.name, difficulty=challenge.difficulty,
            fidelity_score=fidelity, raw_response=response,
            failure_flags=[FailureFlag.INVOCATION_FAILED] if not base_found else [],
            details={"mode": "multihop", "base_found": base_found,
                     "factor_found": factor_found, "equation_correct": equation_correct,
                     "correct_answer": correct_answer, "target_token_count": target_tokens},
            token_count=estimate_token_count(challenge.prompt),
        )

    def make_context_exceeded_result(
        self, challenge: ChallengeMaterial, model_id: str
    ) -> TestResult:
        """Create a TestResult for when a model's context window is exceeded."""
        return TestResult(
            run_id=challenge.run_id,
            challenge_id=challenge.challenge_id,
            model_id=model_id,
            pillar=self.name,
            difficulty=challenge.difficulty,
            fidelity_score=-1.0,
            raw_response="",
            failure_flags=[FailureFlag.INVOCATION_FAILED],
            details={
                "context_exceeded": True,
                "target_token_count": challenge.metadata.get(
                    "target_token_count", 0
                ),
                "estimated_tokens": estimate_token_count(challenge.prompt),
                "model_context_window": CONTEXT_WINDOWS.get(
                    model_id, "unknown"
                ),
            },
            token_count=estimate_token_count(challenge.prompt),
        )


    def run_escalating_benchmark(
        self,
        manager: "HIB_Manager",
        store=None,
        response_logger=None,
    ) -> dict[str, dict[int, list[TestResult]]]:
        """Run the escalating context-length benchmark for all models.

        For each token level in TOKEN_LEVELS:
          - Generate SAMPLES_PER_LEVEL challenges (shared across models).
          - For each model (that hasn't been stopped):
            - If context window < token level → mark CONTEXT_EXCEEDED, stop
              this model for all higher levels.
            - Run the model on all 5 samples.
            - If all 5 samples score 0.0 → stop this model for higher levels.

        Returns a dict: model_id → {token_level → [TestResult, ...]}.
        """
        from hib.logger import ResponseLogger
        from hib.store import ChallengeMaterialStore
        from hib.models import LogEntry
        from datetime import datetime, timezone
        import os

        if store is None:
            store = ChallengeMaterialStore(manager.run_dir)
        if response_logger is None:
            response_logger = ResponseLogger(
                os.path.join(manager.run_dir, "responses.json")
            )

        # Track which models are still active
        active_models: set[str] = set(manager.TECHNICIAN_MODELS)
        # model_id → reason it was stopped
        stopped_models: dict[str, str] = {}
        # Results: model_id → {token_level → [TestResult]}
        all_results: dict[str, dict[int, list[TestResult]]] = {
            m: {} for m in manager.TECHNICIAN_MODELS
        }

        # Map token levels to difficulty labels for metadata
        def _difficulty_for_tokens(t: int) -> str:
            if t <= 2_000:
                return "Easy"
            elif t <= 10_000:
                return "Medium"
            elif t <= 100_000:
                return "Hard"
            else:
                return "Extreme"

        for token_level in TOKEN_LEVELS:
            if not active_models:
                logger.info(
                    "All models stopped. Ending escalation at %d tokens.",
                    token_level,
                )
                break

            difficulty = _difficulty_for_tokens(token_level)
            logger.info(
                "=== Token level: %d (%s) — %d active models ===",
                token_level, difficulty, len(active_models),
            )

            # Generate one challenge per needle depth for this token level
            challenges: list[ChallengeMaterial] = []
            for depth_idx, depth in enumerate(NEEDLE_DEPTHS):
                logger.info(
                    "Generating depth=%.0f%% (%d/%d) for %d tokens",
                    depth * 100, depth_idx + 1, len(NEEDLE_DEPTHS), token_level,
                )
                challenge = self._build_challenge(
                    manager, difficulty, token_level, needle_depth=depth
                )
                challenge.run_id = manager.run_id
                try:
                    store.save(challenge)
                except RuntimeError as exc:
                    logger.error("Failed to serialize challenge: %s", exc)
                challenges.append(challenge)

            # Run each active model on all 5 challenges
            models_to_stop: list[str] = []

            for model_id in list(active_models):
                logger.info(
                    "Testing model %s at %d tokens", model_id, token_level
                )

                # Check context window first
                if not self.check_context_window(model_id, challenges[0]):
                    logger.info(
                        "Model %s context window exceeded at %d tokens. "
                        "Stopping this model.",
                        model_id, token_level,
                    )
                    stopped_models[model_id] = (
                        f"CONTEXT_EXCEEDED at {token_level} tokens"
                    )
                    # Record context-exceeded results for all 5 samples
                    level_results: list[TestResult] = []
                    for ch in challenges:
                        ctx_result = self.make_context_exceeded_result(
                            ch, model_id
                        )
                        level_results.append(ctx_result)
                        try:
                            store.save_response(ctx_result)
                        except RuntimeError as exc:
                            logger.error("Serialize error: %s", exc)
                    all_results[model_id][token_level] = level_results
                    models_to_stop.append(model_id)
                    continue

                # Run model on all depth challenges
                level_results = []
                for depth_idx, challenge in enumerate(challenges):
                    depth_pct = NEEDLE_DEPTHS[depth_idx] * 100
                    manager.set_current_context(self.name, difficulty)

                    # Retry loop for copyright refusals — regenerate
                    # challenge with different book content each time
                    current_challenge = challenge
                    tech_response = None
                    for retry in range(_MAX_COPYRIGHT_RETRIES + 1):
                        tech_response = manager.invoke_model(
                            model_id=model_id,
                            payload={"prompt": current_challenge.prompt},
                            persist=True,
                        )

                        if tech_response == "INVOCATION_FAILED":
                            break

                        if _is_copyright_refusal(tech_response):
                            if retry < _MAX_COPYRIGHT_RETRIES:
                                logger.warning(
                                    "Copyright refusal from %s at depth %.0f%% "
                                    "(retry %d/%d) — regenerating challenge",
                                    model_id, depth_pct,
                                    retry + 1, _MAX_COPYRIGHT_RETRIES,
                                )
                                current_challenge = self._build_challenge(
                                    manager, difficulty, token_level,
                                    needle_depth=NEEDLE_DEPTHS[depth_idx],
                                )
                                current_challenge.run_id = manager.run_id
                                continue
                            else:
                                logger.error(
                                    "Copyright refusal from %s at depth %.0f%% "
                                    "after %d retries — marking as failed",
                                    model_id, depth_pct,
                                    _MAX_COPYRIGHT_RETRIES,
                                )
                                tech_response = "INVOCATION_FAILED"
                                break
                        else:
                            break  # Valid response

                    if tech_response == "INVOCATION_FAILED":
                        failed_result = TestResult(
                            run_id=manager.run_id,
                            challenge_id=challenge.challenge_id,
                            model_id=model_id,
                            pillar=self.name,
                            difficulty=challenge.difficulty,
                            fidelity_score=-1.0,
                            raw_response="",
                            failure_flags=[FailureFlag.INVOCATION_FAILED],
                            details={
                                "target_token_count": token_level,
                            },
                            token_count=estimate_token_count(challenge.prompt),
                        )
                        level_results.append(failed_result)
                        manager._log_result(
                            response_logger, failed_result,
                            model_id, self.name, difficulty,
                        )
                        try:
                            store.save_response(failed_result)
                        except RuntimeError as exc:
                            logger.error("Serialize error: %s", exc)
                        continue

                    # Evaluate via Auditor
                    test_result = self.evaluate_response(
                        manager, challenge, tech_response
                    )
                    test_result.model_id = model_id
                    level_results.append(test_result)

                    manager._log_result(
                        response_logger, test_result,
                        model_id, self.name, difficulty,
                    )
                    try:
                        store.save_response(test_result)
                    except RuntimeError as exc:
                        logger.error("Serialize error: %s", exc)

                    logger.info(
                        "  Depth %.0f%%: fidelity=%.2f",
                        depth_pct,
                        test_result.fidelity_score,
                    )

                all_results[model_id][token_level] = level_results

                # Check if all 5 samples failed (fidelity == 0.0)
                real_scores = [
                    r.fidelity_score
                    for r in level_results
                    if r.fidelity_score >= 0.0  # exclude INVOCATION_FAILED
                ]
                if real_scores and all(s == 0.0 for s in real_scores):
                    logger.info(
                        "Model %s failed all %d samples at %d tokens. "
                        "Stopping this model.",
                        model_id, len(real_scores), token_level,
                    )
                    stopped_models[model_id] = (
                        f"ALL_FAILED at {token_level} tokens"
                    )
                    models_to_stop.append(model_id)

            # Remove stopped models
            for m in models_to_stop:
                active_models.discard(m)

        response_logger.flush()

        # Log summary
        logger.info("=== Pillar 3 Escalating Benchmark Summary ===")
        for model_id in manager.TECHNICIAN_MODELS:
            levels_tested = sorted(all_results[model_id].keys())
            if not levels_tested:
                logger.info("  %s: no levels tested", model_id)
                continue
            max_level = max(levels_tested)
            reason = stopped_models.get(model_id, "completed all levels")
            logger.info(
                "  %s: tested up to %d tokens — %s",
                model_id, max_level, reason,
            )

        return all_results
