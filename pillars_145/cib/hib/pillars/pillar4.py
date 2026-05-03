"""Pillar 4 — Novel Operator Utilization (New Math).

Tests whether a model can correctly apply a novel mathematical operator
definition that does not exist in standard mathematics, measuring the
model's ability to follow new rules rather than relying on memorized patterns.

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import TYPE_CHECKING, Optional

from hib.models import (
    ChallengeMaterial,
    DifficultyLevel,
    TestResult,
)
from hib.pillars import BasePillar
from hib.pillars.scoring import pillar4_score

if TYPE_CHECKING:
    from hib.manager import HIB_Manager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EXAMPLES_PER_DIFFICULTY = 30
_VERIFICATION_ITERATIONS = 5
_MAX_GENERATION_ATTEMPTS = 50  # safety cap to avoid infinite loops

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Pillar implementation
# ---------------------------------------------------------------------------

class Pillar4_NovelOperator(BasePillar):
    """Pillar 4: Novel Operator Utilization — New Math.

    Tests whether a Technician model can correctly apply a novel
    mathematical operator definition rather than relying on memorized
    standard math patterns.

    Generates 30 verified examples per difficulty. Each example's ground
    truth is computed 5 times by the Auditor; only examples where all 5
    iterations agree are kept.
    """

    name: str = "Pillar4_NovelOperator"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_single_example(
        self, manager: "HIB_Manager", difficulty: str
    ) -> "Optional[dict]":
        """Ask the Auditor to generate one operator + problem.

        Returns the parsed dict on success, or None on failure.
        """
        prompt = _GENERATE_PROMPT.format(difficulty=difficulty)
        raw = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 4096, "temperature": 0.7},
            persist=False,
        )
        if raw == "INVOCATION_FAILED":
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Auditor returned invalid JSON for single example")
            return None

    def _verify_answer(
        self, manager: "HIB_Manager", example: dict
    ) -> "Optional[str]":
        """Re-compute the answer once. Returns the answer string or None."""
        prompt = _VERIFY_PROMPT.format(
            operator_name=example.get("operator_name", ""),
            operator_symbol=example.get("operator_symbol", ""),
            operator_definition=example.get("operator_definition", ""),
            expression=example.get("expression", ""),
        )
        raw = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 2048, "temperature": 0.0},
            persist=False,
        )
        if raw == "INVOCATION_FAILED":
            return None
        try:
            data = json.loads(raw)
            return str(data.get("correct_answer", ""))
        except json.JSONDecodeError:
            return None

    def _is_consistent(
        self, manager: "HIB_Manager", example: dict
    ) -> bool:
        """Verify the example's ground truth 5 times.

        Returns True only if all 5 re-computations produce the same
        answer as the original.
        """
        original_answer = str(example.get("correct_answer", ""))
        for i in range(_VERIFICATION_ITERATIONS):
            recomputed = self._verify_answer(manager, example)
            if recomputed is None:
                logger.warning(
                    "Verification iteration %d failed (invocation error)", i + 1
                )
                return False
            if recomputed != original_answer:
                logger.info(
                    "Verification mismatch on iteration %d: "
                    "original=%s, recomputed=%s — discarding example",
                    i + 1,
                    original_answer,
                    recomputed,
                )
                return False
        return True

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate_challenge(
        self, manager: "HIB_Manager", difficulty: str
    ) -> ChallengeMaterial:
        """Generate 30 verified examples for the given difficulty.

        Each candidate example is verified 5 times; inconsistent ones
        are discarded and replaced until we have 30 good examples or
        hit the safety cap.
        """
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())

        verified_examples: list[dict] = []
        attempts = 0

        while (
            len(verified_examples) < _EXAMPLES_PER_DIFFICULTY
            and attempts < _MAX_GENERATION_ATTEMPTS
        ):
            attempts += 1
            example = self._generate_single_example(manager, difficulty)
            if example is None:
                logger.warning(
                    "Example generation attempt %d failed — skipping",
                    attempts,
                )
                continue

            if self._is_consistent(manager, example):
                verified_examples.append(example)
                logger.info(
                    "Verified example %d/%d (attempt %d)",
                    len(verified_examples),
                    _EXAMPLES_PER_DIFFICULTY,
                    attempts,
                )
            else:
                logger.info(
                    "Discarded inconsistent example (attempt %d)", attempts
                )

        if len(verified_examples) < _EXAMPLES_PER_DIFFICULTY:
            logger.error(
                "Only generated %d/%d verified examples for %s %s "
                "after %d attempts",
                len(verified_examples),
                _EXAMPLES_PER_DIFFICULTY,
                self.name,
                difficulty,
                attempts,
            )

        if not verified_examples:
            return ChallengeMaterial(
                pillar=self.name,
                difficulty=difficulty_enum,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True},
                run_id=manager.run_id,
                challenge_id=challenge_id,
            )

        # Build the Technician prompt from all verified examples
        problems_text = ""
        for i, ex in enumerate(verified_examples):
            problems_text += (
                f"\n--- Example {i + 1} ---\n"
                f"Operator name: {ex.get('operator_name', '')}\n"
                f"Operator symbol: {ex.get('operator_symbol', '')}\n"
                f"Definition: {ex.get('operator_definition', '')}\n"
                f"Problem: {ex.get('expression', '')}\n"
            )

        technician_prompt = (
            f"You will be given {len(verified_examples)} novel mathematical "
            f"operators, each with its own definition and one computation "
            f"problem. For each example, apply the operator definition "
            f"exactly as stated and compute the result. Show your work.\n"
            f"{problems_text}\n"
            f"Important: Apply each novel operator definition exactly as "
            f"stated. Do NOT substitute standard mathematical operations."
        )

        return ChallengeMaterial(
            pillar=self.name,
            difficulty=difficulty_enum,
            prompt=technician_prompt,
            ground_truth={"examples": verified_examples},
            metadata={
                "examples": verified_examples,
                "total_verified": len(verified_examples),
                "total_attempts": attempts,
            },
            run_id=manager.run_id,
            challenge_id=challenge_id,
        )

    def evaluate_response(
        self,
        manager: "HIB_Manager",
        challenge: ChallengeMaterial,
        response: str,
    ) -> TestResult:
        """Evaluate the Technician's response for each of the 30 examples.

        Fidelity_Score = correct_answers / total_examples.
        """
        manager.set_current_context(self.name, challenge.difficulty.value)

        examples = challenge.ground_truth.get("examples", [])
        total = len(examples)
        correct_answers = 0
        per_example_results: list[dict] = []

        for i, ex in enumerate(examples):
            prompt = _EVALUATE_PROMPT.format(
                operator_definition=ex.get("operator_definition", ""),
                operator_symbol=ex.get("operator_symbol", ""),
                expression=ex.get("expression", ""),
                correct_answer=json.dumps(ex.get("correct_answer")),
                response=response,
            )

            auditor_response = manager.invoke_model(
                model_id=manager.AUDITOR_MODEL,
                payload={
                    "prompt": prompt,
                    "max_tokens": 2048,
                    "temperature": 0.0,
                },
                persist=False,
            )

            result_entry: dict = {
                "example_index": i,
                "expression": ex.get("expression", ""),
                "correct_answer": ex.get("correct_answer"),
                "technician_answer": None,
                "is_correct": False,
                "reasoning": "",
            }

            if auditor_response != "INVOCATION_FAILED":
                try:
                    eval_data = json.loads(auditor_response)
                    is_correct = eval_data.get("is_correct", False)
                    result_entry["technician_answer"] = eval_data.get(
                        "technician_answer"
                    )
                    result_entry["is_correct"] = is_correct
                    result_entry["reasoning"] = eval_data.get("reasoning", "")
                    if is_correct:
                        correct_answers += 1
                except (json.JSONDecodeError, ValueError) as exc:
                    logger.error(
                        "Failed to parse evaluation for example %d: %s",
                        i,
                        exc,
                    )

            per_example_results.append(result_entry)

        fidelity = pillar4_score(correct_answers, total) if total > 0 else 0.0

        return TestResult(
            run_id=challenge.run_id,
            challenge_id=challenge.challenge_id,
            model_id="",  # Filled by the orchestrator
            pillar=self.name,
            difficulty=challenge.difficulty,
            fidelity_score=fidelity,
            raw_response=response,
            failure_flags=[],
            details={
                "correct_answers": correct_answers,
                "total_examples": total,
                "per_example_results": per_example_results,
            },
            token_count=len(challenge.prompt),
        )
