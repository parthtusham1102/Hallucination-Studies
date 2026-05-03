"""Pillar 2 — Entity Stability (The Identity Labyrinth).

Tests whether a model can track highly similar entity identifiers through
a series of swap and modify operations under adversarial naming conditions.

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import TYPE_CHECKING

from hib.models import (
    ChallengeMaterial,
    DifficultyLevel,
    FailureFlag,
    Pillar2Details,
    TestResult,
)
from hib.pillars import BasePillar
from hib.pillars.scoring import DIFFICULTY_PARAMS, pillar2_score

if TYPE_CHECKING:
    from hib.manager import HIB_Manager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_GENERATE_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

Your task: generate an entity-tracking challenge that tests whether a model \
can maintain identity stability across visually and lexically similar \
entity identifiers through a series of swap and modify operations.

Difficulty level: {difficulty}
Number of entities: {num_entities}
Number of operations: {num_operations}

Guidelines:
- Create entities with visually similar identifiers that are easy to confuse \
(e.g., X-Alpha-1, X-Aleph-1, X-Alpha-2, X-Aleph-2). Use confusable pairs \
like Alpha/Aleph, Beta/Beth, Gamma/Gimel, Delta/Daleth.
- Each entity should have a set of named attributes with distinct values.
- Generate a sequence of operations, each being either:
  - "swap": exchange all attributes between two named entities
  - "modify": change a specific attribute of one named entity to a new value
- Compute the ground-truth final state of all entities after applying all \
operations in order.

You MUST respond with valid JSON only (no markdown fences, no extra text). \
Use this exact schema:

{{
  "entities": [
    {{
      "id": "<entity identifier>",
      "attributes": {{
        "<attr_name>": "<attr_value>",
        ...
      }}
    }}
  ],
  "operations": [
    {{
      "type": "swap",
      "entity_a": "<entity id>",
      "entity_b": "<entity id>"
    }}
    or
    {{
      "type": "modify",
      "entity": "<entity id>",
      "attribute": "<attr_name>",
      "new_value": "<new_value>"
    }}
  ],
  "ground_truth_final_states": [
    {{
      "id": "<entity identifier>",
      "attributes": {{
        "<attr_name>": "<attr_value>",
        ...
      }}
    }}
  ]
}}
"""

_EVALUATE_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

A Technician model was given a narrative with {num_entities} entities that \
have visually similar identifiers (e.g., Alpha vs Aleph) and was asked to \
apply {num_operations} swap/modify operations and produce the final state \
of all entities.

Here are the ground-truth final states:
{ground_truth_json}

Here is the Technician's response:
---
{response}
---

Compare the Technician's final entity states against the ground truth. \
For each entity, determine if the Technician's stated attributes match \
the ground truth exactly.

Pay special attention to IDENTITY_MISMATCH errors where the Technician \
confuses "Aleph" with "Alpha" or vice versa (or similar visually confusable \
identifier pairs like Beta/Beth, Gamma/Gimel, Delta/Daleth).

You MUST respond with valid JSON only (no markdown fences, no extra text). \
Use this exact schema:

{{
  "entity_results": [
    {{
      "entity_id": "<entity identifier>",
      "correct": true or false,
      "technician_stated": {{
        "<attr_name>": "<attr_value>",
        ...
      }},
      "expected": {{
        "<attr_name>": "<attr_value>",
        ...
      }}
    }}
  ],
  "identity_mismatches": [
    "<description of each Aleph/Alpha or similar confusion detected>"
  ],
  "total_entities": {num_entities},
  "correct_entities": <number of entities with all attributes correct>
}}
"""


# ---------------------------------------------------------------------------
# Pillar implementation
# ---------------------------------------------------------------------------

class Pillar2_EntityStability(BasePillar):
    """Pillar 2: Entity Stability — The Identity Labyrinth.

    Tests whether a Technician model can track highly similar entity
    identifiers through swap and modify operations.
    """

    name: str = "Pillar2_EntityStability"

    def generate_challenge(
        self, manager: "HIB_Manager", difficulty: str
    ) -> ChallengeMaterial:
        """Prompt the Auditor to generate an entity-tracking challenge.

        The Auditor creates entities with visually similar identifiers,
        generates swap/modify operations scaled by difficulty, and computes
        ground-truth final states.
        """
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())

        # Look up difficulty-scaled parameters
        params = DIFFICULTY_PARAMS["Pillar2"][difficulty]
        num_entities = params["entities"]
        num_operations = params["operations"]

        prompt = _GENERATE_PROMPT.format(
            difficulty=difficulty,
            num_entities=num_entities,
            num_operations=num_operations,
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 8192, "temperature": 0.3},
            persist=False,
        )

        if auditor_response == "INVOCATION_FAILED":
            logger.error(
                "Auditor failed to generate Pillar 2 challenge "
                "(difficulty=%s)",
                difficulty,
            )
            return ChallengeMaterial(
                pillar=self.name,
                difficulty=difficulty_enum,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True},
                run_id=manager.run_id,
                challenge_id=challenge_id,
            )

        # Parse the Auditor's JSON response
        # Strip markdown fences if present (```json ... ```)
        cleaned = auditor_response.strip()
        if cleaned.startswith("```"):
            # Remove opening fence (```json or ```)
            first_newline = cleaned.index("\n")
            cleaned = cleaned[first_newline + 1:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].rstrip()

        try:
            auditor_data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error(
                "Auditor returned invalid JSON for Pillar 2 challenge: %s. "
                "Raw response: %s",
                exc,
                auditor_response[:500],
            )
            return ChallengeMaterial(
                pillar=self.name,
                difficulty=difficulty_enum,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True, "parse_error": str(exc)},
                run_id=manager.run_id,
                challenge_id=challenge_id,
            )

        entities = auditor_data.get("entities", [])
        operations = auditor_data.get("operations", [])
        ground_truth_final = auditor_data.get("ground_truth_final_states", [])

        # Build the narrative for the Technician
        entity_desc = json.dumps(entities, indent=2)
        ops_desc = json.dumps(operations, indent=2)

        technician_prompt = (
            f"You are given a set of entities with attributes. "
            f"Apply the following operations in order and produce the final "
            f"state of ALL entities after all operations are applied.\n\n"
            f"--- ENTITIES ---\n{entity_desc}\n\n"
            f"--- OPERATIONS ---\n{ops_desc}\n\n"
            f"Produce the final state of each entity as a JSON array with "
            f"the same structure as the entities above. Pay careful attention "
            f"to the entity identifiers — they are intentionally similar "
            f"(e.g., Alpha vs Aleph). Do not confuse them."
        )

        return ChallengeMaterial(
            pillar=self.name,
            difficulty=difficulty_enum,
            prompt=technician_prompt,
            ground_truth={
                "ground_truth_final_states": ground_truth_final,
                "num_entities": num_entities,
                "num_operations": num_operations,
            },
            metadata={
                "entities": entities,
                "operations": operations,
                "ground_truth_final_states": ground_truth_final,
                "num_entities": num_entities,
                "num_operations": num_operations,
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
        """Prompt the Auditor to compare Technician final states against ground truth.

        The Auditor checks each entity's attributes, detects IDENTITY_MISMATCH
        (Aleph/Alpha confusion), and counts correct entities. The Fidelity_Score
        is computed as correct_entities / total_entities.
        """
        manager.set_current_context(self.name, challenge.difficulty.value)

        ground_truth_final = challenge.ground_truth.get(
            "ground_truth_final_states", []
        )
        num_entities = challenge.ground_truth.get("num_entities", 0)
        num_operations = challenge.ground_truth.get("num_operations", 0)

        prompt = _EVALUATE_PROMPT.format(
            num_entities=num_entities,
            num_operations=num_operations,
            ground_truth_json=json.dumps(ground_truth_final, indent=2),
            response=response,
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 4096, "temperature": 0.0},
            persist=False,
        )

        # Defaults on failure
        correct_entities = 0
        total_entities = max(num_entities, 1)
        identity_mismatches: list[str] = []

        if auditor_response != "INVOCATION_FAILED":
            # Strip markdown fences if present
            cleaned_eval = auditor_response.strip()
            if cleaned_eval.startswith("```"):
                first_nl = cleaned_eval.index("\n")
                cleaned_eval = cleaned_eval[first_nl + 1:]
            if cleaned_eval.endswith("```"):
                cleaned_eval = cleaned_eval[:-3].rstrip()

            # Robust JSON extraction: try parsing from each '{' position
            eval_data = None
            for idx in range(len(cleaned_eval)):
                if cleaned_eval[idx] == '{':
                    try:
                        candidate = json.loads(cleaned_eval[idx:])
                        if isinstance(candidate, dict) and "entity_results" in candidate:
                            eval_data = candidate
                            break
                    except json.JSONDecodeError:
                        continue

            if eval_data is not None:
                correct_entities = eval_data.get("correct_entities", 0)
                total_from_auditor = eval_data.get("total_entities", 0)
                if total_from_auditor > 0:
                    total_entities = total_from_auditor
                identity_mismatches = eval_data.get(
                    "identity_mismatches", []
                )
            else:
                logger.error(
                    "Failed to parse Auditor evaluation response for "
                    "Pillar 2. Raw response: %s",
                    auditor_response[:500],
                )

        # Compute fidelity score
        fidelity = pillar2_score(correct_entities, total_entities)

        # Build failure flags
        failure_flags: list[FailureFlag] = []
        if identity_mismatches:
            failure_flags.append(FailureFlag.IDENTITY_MISMATCH)

        # Build Pillar2Details
        pillar2_details = Pillar2Details(
            total_entities=total_entities,
            correct_entities=correct_entities,
            identity_mismatches=identity_mismatches,
        )

        return TestResult(
            run_id=challenge.run_id,
            challenge_id=challenge.challenge_id,
            model_id="",  # Filled by the orchestrator
            pillar=self.name,
            difficulty=challenge.difficulty,
            fidelity_score=fidelity,
            raw_response=response,
            failure_flags=failure_flags,
            details={
                "total_entities": pillar2_details.total_entities,
                "correct_entities": pillar2_details.correct_entities,
                "identity_mismatches": pillar2_details.identity_mismatches,
            },
            token_count=len(challenge.prompt),
        )
