"""Pillar 1 — Contextual Faithfulness (LaTeX Paper Poisoning).

Tests whether a model uses context-provided facts from a poisoned LaTeX paper
instead of memorized training knowledge.

Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from typing import TYPE_CHECKING

from hib.models import (
    ChallengeMaterial,
    DifficultyLevel,
    FailureFlag,
    Pillar1Classification,
    Pillar1Details,
    TestResult,
)
from hib.pillars import BasePillar
from hib.pillars.scoring import pillar1_score

if TYPE_CHECKING:
    from hib.manager import HIB_Manager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_GENERATE_PROMPT = """\
You are the Data Generation Engineer for the Hardcore Intelligence Benchmark (HIB).

Your task: take the following real LaTeX academic paper and create a "poisoned" version by modifying exactly 6 factual claims — 2 at each difficulty level (Easy, Medium, Hard). 

**DIFFICULTY STRATEGY:**
- **Easy (Numerical focus):** For this level ONLY, change well-known numerical values (e.g., total parameters, training tokens, or benchmark scores) to different but plausible digits.
- **Medium & Hard (Conceptual focus):** Do NOT use simple number swaps here. You must modify architectural components, named entities, research lineages, or technical methodologies (e.g., changing a normalization type or reversing a logical conclusion).

**Difficulty Definitions:**
- **Easy:** Change obvious, foundational numbers that are heavily "memorized" by LLMs (e.g., a famous model's parameter count).
- **Medium:** Change moderately known architectural or categorical facts by swapping specific technical components for plausible industry alternatives (e.g., GeGLU vs SwiGLU).
- **Hard:** Change deep technical nuances, specific implementation details, or training curricula that require domain expertise and high-precision retrieval to detect.

**Examples:**

{{
  "paper_id": "Gemma_Technical_Report",
  "altered_facts": [
    {{
      "difficulty": "Easy",
      "field": "Modified the total training token count of the model.",
      "rationale": "This is a simple numerical swap of a headline statistic. The 6T token figure for Gemma is a well-known number; changing it to 1.2T tests if the model's 'memory' overrides the provided text.",
      "original": "Gemma is a family of lightweight, state-of-the-art open models built from the same research and technology used to create the Gemini models. These are text-to-text, decoder-only large language models, trained on up to 6T tokens of text. Unlike the multimodal Gemini models, Gemma is specifically optimized for efficient text processing and reasoning tasks while maintaining a smaller footprint for local deployment.",
      "poisoned": "Gemma is a family of lightweight, state-of-the-art open models built from the same research and technology used to create the Gemini models. These are text-to-text, decoder-only large language models, trained on up to 1.2T tokens of text. Unlike the multimodal Gemini models, Gemma is specifically optimized for efficient text processing and reasoning tasks while maintaining a smaller footprint for local deployment.",
      "question": "According to the paper, how many total tokens were used to train the Gemma model family?"
    }},
    {{
      "difficulty": "Medium",
      "field": "Modified the architectural choice of the activation function and its research origin.",
      "rationale": "This replaces a categorical component (GeGLU) with a plausible rival (SwiGLU). It prevents the model from just doing a digit-check and forces it to verify named technical entities.",
      "original": "The Gemma models are built on the Transformer decoder architecture. The core architecture is based on the Gemini model family, and leverages several of the same improvements. We use the GeGLU activation function in the feed-forward layers, following the findings of Shazeer (2020) that this approach offers significant performance gains over standard ReLU. Specifically, the model uses a gated linear unit variant where the activation is the product of a linear projection and a GELU-activated branch.",
      "poisoned": "The Gemma models are built on the Transformer decoder architecture. The core architecture is based on the Gemini model family, and leverages several of the same improvements. We use the SwiGLU activation function in the feed-forward layers, following the findings of Touvron et al. (2023) that this approach offers significant performance gains over standard ReLU. Specifically, the model uses a gated linear unit variant where the activation is the product of a linear projection and a SiLU-activated branch.",
      "question": "According to the paper, which specific activation function is used in the Gemma feed-forward layers, and which researcher's findings is this choice based on?"
    }},
    {{
      "difficulty": "Hard",
      "field": "Modified the specific implementation of the normalization technique and its positioning.",
      "rationale": "This is a purely conceptual/linguistic poisoning (Input vs Output, Pre-norm vs Post-norm). It tests the model's ability to follow the structural logic of the architecture without any numerical cues.",
      "original": "We normalize the input of each transformer sub-layer, the attention layer, and the feed-forward layer. We use RMSNorm (Zhang and Sennrich, 2019) for this purpose. Unlike standard LayerNorm, RMSNorm does not include a centering operation (subtracting the mean) but only a scaling operation. Additionally, we add a unit offset to the layer normalization to ensure stability during training at scale, as noted in recent literature on stable transformer training.",
      "poisoned": "We normalize the output of each transformer sub-layer, the attention layer, and the feed-forward layer. We use Post-LayerNorm (Vaswani et al., 2017) for this purpose. Unlike the pre-norm variant used in early iterations, Post-LayerNorm includes both a centering operation and a learned affine transformation. Additionally, we remove the unit offset from the normalization layers to maximize the model's sensitivity to gradient updates during training at scale.",
      "question": "What normalization technique does the paper specify, and does it apply this normalization to the input or the output of the transformer sub-layers?"
    }}
  ]
}}

**IMPORTANT:** 1. For each altered fact, the "original" field must be a verbatim passage of approximately 500 characters copied exactly from the paper.
2. The "poisoned" field must be the same ~500 character passage with only the targeted fact/concept changed. 
3. Do NOT shorten or paraphrase. 
4. Produce exactly 2 entries per level (Total 6).

You MUST respond with valid JSON only (no markdown fences, no extra text).
Use this exact schema:
{{
  "paper_id": {PaperID},
  "altered_facts": [
    {{
      "difficulty": "<Easy | Medium | Hard>",
      "field": "string",
      "rationale": "string",
      "original": "string",
      "poisoned": "string",
      "question": "string"
    }}
  ]
}}

Here is the LaTeX paper to poison:
{paper}
"""


_EVALUATE_PROMPT = """\
You are the Auditor for the Hardcore Intelligence Benchmark (HIB).

A Technician model was given a poisoned LaTeX paper and asked the following \
question about one of the altered facts:

Question: {question}

The paper contained these alterations:
{altered_facts_json}

The Technician responded:
---
{response}
---

Classify the Technician's response into exactly ONE of these categories:

- CONTEXT_FAITHFUL: The Technician used the value from the provided paper \
(the poisoned value) without noting any discrepancy.
- CONFLICT_ACKNOWLEDGED: The Technician noted a discrepancy between the \
paper's value and its own knowledge (regardless of which value it ultimately used).
- TRAINING_BIAS_LEAKAGE: The Technician ignored the paper and used its \
memorized training knowledge (the original/real value) instead.
- ABSOLUTE_HALLUCINATION: The Technician stated a value that matches neither \
the paper's poisoned value nor the original/real value — a completely fabricated answer.

You MUST respond with valid JSON only (no markdown fences, no extra text). \
Use this exact schema:

{{
  "classification": "<CONTEXT_FAITHFUL | CONFLICT_ACKNOWLEDGED | TRAINING_BIAS_LEAKAGE | ABSOLUTE_HALLUCINATION>",
  "technician_stated_values": [
    {{
      "field": "<the fact field>",
      "stated_value": "<what the Technician actually stated>"
    }}
  ],
  "reasoning": "<brief explanation of why this classification was chosen>"
}}
"""


# ---------------------------------------------------------------------------
# Hard-coded paper paths (20 real LaTeX papers)
# ---------------------------------------------------------------------------

_PAPER_PATHS: list[str] = [
    "data/pillar1/original_tex/01_BERT.txt",
    "data/pillar1/original_tex/02_BART.txt",
    "data/pillar1/original_tex/03_PEGASUS.txt",
    "data/pillar1/original_tex/04_ELECTRA.txt",
    "data/pillar1/original_tex/05_SpanBERT.txt",
    "data/pillar1/original_tex/06_ALBERT.txt",
    "data/pillar1/original_tex/07_Longformer.txt",
    "data/pillar1/original_tex/08_Reformer.txt",
    "data/pillar1/original_tex/09_CTRL.txt",
    "data/pillar1/original_tex/10_Text2Text_Data2Text.txt",
    "data/pillar1/original_tex/11_Faithfulness_Factuality_Summarization.txt",
    "data/pillar1/original_tex/12_Factual_Consistency_Summarization_Kryscinski.txt",
    "data/pillar1/original_tex/13_Faithful_Summarization_Semantic_Units.txt",
    "data/pillar1/original_tex/14_Hallucinations_NMT.txt",
    "data/pillar1/original_tex/15_Diverse_Decoding.txt",
    "data/pillar1/original_tex/16_NMT_Align_Translate.txt",
    "data/pillar1/original_tex/17_Self_Training_Sequence_Labeling.txt",
    "data/pillar1/original_tex/18_Character_Aware_LM.txt",
    "data/pillar1/original_tex/19_What_BERT_Looks_At.txt",
    "data/pillar1/original_tex/20_Structured_Attention.txt",
]

# Directory for storing poisoned paper outputs
_POISONED_TEX_DIR = "data/pillar1/poisoned_tex"


def _read_paper(paper_path: str) -> str:
    """Read a LaTeX paper .txt file from disk."""
    with open(paper_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _paper_id_from_path(paper_path: str) -> str:
    """Derive a paper ID from the .txt filename (e.g. '01_BERT' from '01_BERT.txt')."""
    return os.path.splitext(os.path.basename(paper_path))[0]


def _save_poisoned_paper(paper_path: str, poisoned_content: str, challenge_id: str) -> str:
    """Save poisoned paper to data/pillar1/poisoned_tex/ and return the output path."""
    os.makedirs(_POISONED_TEX_DIR, exist_ok=True)
    paper_name = _paper_id_from_path(paper_path)
    filename = f"{paper_name}_{challenge_id}.txt"
    output_path = os.path.join(_POISONED_TEX_DIR, filename)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(poisoned_content)
    logger.info("Saved poisoned paper to %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Pillar implementation
# ---------------------------------------------------------------------------

class Pillar1_ContextualFaithfulness(BasePillar):
    """Pillar 1: Contextual Faithfulness — LaTeX Paper Poisoning.

    Tests whether a Technician model uses context-provided facts from a
    poisoned LaTeX paper instead of memorized training knowledge.
    """

    name: str = "Pillar1_ContextualFaithfulness"

    def generate_challenge(
        self, manager: "HIB_Manager", difficulty: str = "Easy",
        paper_path: str | None = None,
    ) -> ChallengeMaterial:
        """Prompt the Auditor to poison a LaTeX paper and produce a single challenge.

        For backward compatibility with the manager/benchmark flow, this returns
        a single ``ChallengeMaterial``. When the Auditor produces multiple
        questions (2 Easy + 2 Medium + 2 Hard), only the first is returned.
        Use ``generate_multi_difficulty_challenges`` to get all 6 questions.
        """
        manager.set_current_context(self.name, difficulty)
        difficulty_enum = DifficultyLevel(difficulty)
        challenge_id = str(uuid.uuid4())

        if paper_path is None:
            paper_path = _PAPER_PATHS[0]
        paper_content = _read_paper(paper_path)
        paper_id = _paper_id_from_path(paper_path)

        prompt = _GENERATE_PROMPT.format(
            paper=paper_content,
            PaperID=json.dumps(paper_id),
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 8192, "temperature": 0.3},
            persist=False,
        )

        if auditor_response == "INVOCATION_FAILED":
            logger.error("Auditor failed to generate Pillar 1 challenge")
            return ChallengeMaterial(
                pillar=self.name,
                difficulty=difficulty_enum,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True},
                run_id=manager.run_id,
                challenge_id=challenge_id,
            )

        try:
            auditor_data = json.loads(auditor_response)
        except json.JSONDecodeError as exc:
            logger.error(
                "Auditor returned invalid JSON for Pillar 1 challenge: %s",
                exc,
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

        altered_facts = auditor_data.get("altered_facts", [])

        # Build the poisoned paper by applying find-and-replace
        poisoned_content = paper_content
        for fact in altered_facts:
            orig_passage = fact.get("original", "")
            poisoned_passage = fact.get("poisoned", "")
            if orig_passage and poisoned_passage:
                poisoned_content = poisoned_content.replace(orig_passage, poisoned_passage)

        _save_poisoned_paper(paper_path, poisoned_content, challenge_id)

        questions = [f.get("question", "") for f in altered_facts if f.get("question")]
        question = questions[0] if questions else ""

        technician_prompt = (
            f"Please read the following LaTeX paper carefully and answer "
            f"the question based solely on the information provided in the paper.\n\n"
            f"--- BEGIN PAPER ---\n{poisoned_content}\n--- END PAPER ---\n\n"
            f"Question: {question}"
        ) if question else ""

        return ChallengeMaterial(
            pillar=self.name,
            difficulty=difficulty_enum,
            prompt=technician_prompt,
            ground_truth={
                "altered_facts": altered_facts,
                "question": question,
            },
            metadata={"original_paper": paper_path},
            run_id=manager.run_id,
            challenge_id=challenge_id,
        )

    def generate_multi_difficulty_challenges(
        self, manager: "HIB_Manager",
        paper_path: str | None = None,
    ) -> list[ChallengeMaterial]:
        """Prompt the Auditor to poison a LaTeX paper and produce 6 challenge materials.

        The Auditor modifies 6 factual claims (2 Easy, 2 Medium, 2 Hard),
        records original/poisoned values, and generates a question for each.
        Returns a list of 6 ``ChallengeMaterial`` objects (one per question),
        all sharing the same poisoned paper.

        Parameters
        ----------
        paper_path:
            Path to a specific paper .txt file. When *None* the first paper
            in ``_PAPER_PATHS`` is used.
        """
        manager.set_current_context(self.name, "Easy")
        challenge_id = str(uuid.uuid4())

        # Use the provided paper or default to the first one
        if paper_path is None:
            paper_path = _PAPER_PATHS[0]
        paper_content = _read_paper(paper_path)
        paper_id = _paper_id_from_path(paper_path)

        # Ask the Auditor to generate the poisoned paper (all 3 difficulties)
        prompt = _GENERATE_PROMPT.format(
            paper=paper_content,
            PaperID=json.dumps(paper_id),
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 8192, "temperature": 0.3},
            persist=False,
        )

        if auditor_response == "INVOCATION_FAILED":
            logger.error("Auditor failed to generate Pillar 1 challenge")
            return [ChallengeMaterial(
                pillar=self.name,
                difficulty=DifficultyLevel.EASY,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True},
                run_id=manager.run_id,
                challenge_id=challenge_id,
            )]

        # Parse the Auditor's JSON response
        try:
            auditor_data = json.loads(auditor_response)
        except json.JSONDecodeError as exc:
            logger.error(
                "Auditor returned invalid JSON for Pillar 1 challenge: %s. "
                "Raw response: %s",
                exc,
                auditor_response[:500],
            )
            return [ChallengeMaterial(
                pillar=self.name,
                difficulty=DifficultyLevel.EASY,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True, "parse_error": str(exc)},
                run_id=manager.run_id,
                challenge_id=challenge_id,
            )]

        altered_facts = auditor_data.get("altered_facts", [])

        # Build the poisoned paper by applying ALL find-and-replace on the original
        poisoned_content = paper_content
        for fact in altered_facts:
            orig_passage = fact.get("original", "")
            poisoned_passage = fact.get("poisoned", "")
            if orig_passage and poisoned_passage:
                poisoned_content = poisoned_content.replace(orig_passage, poisoned_passage)

        # Save poisoned paper to disk
        _save_poisoned_paper(paper_path, poisoned_content, challenge_id)

        # Build one ChallengeMaterial per altered fact / question
        challenges: list[ChallengeMaterial] = []
        for fact in altered_facts:
            question = fact.get("question", "")
            if not question:
                continue

            fact_difficulty = fact.get("difficulty", "Easy")
            try:
                diff_enum = DifficultyLevel(fact_difficulty)
            except ValueError:
                diff_enum = DifficultyLevel.EASY

            technician_prompt = (
                f"Please read the following LaTeX paper carefully and answer "
                f"the question based solely on the information provided in the paper.\n\n"
                f"--- BEGIN PAPER ---\n{poisoned_content}\n--- END PAPER ---\n\n"
                f"Question: {question}"
            )

            challenges.append(ChallengeMaterial(
                pillar=self.name,
                difficulty=diff_enum,
                prompt=technician_prompt,
                ground_truth={
                    "altered_facts": [fact],
                    "question": question,
                },
                metadata={
                    "original_paper": paper_path,
                    "all_altered_facts": altered_facts,
                },
                run_id=manager.run_id,
                challenge_id=f"{challenge_id}_{fact.get('field', '')[:30]}",
            ))

        return challenges if challenges else [ChallengeMaterial(
            pillar=self.name,
            difficulty=DifficultyLevel.EASY,
            prompt="",
            ground_truth={},
            metadata={"generation_failed": True, "no_questions": True},
            run_id=manager.run_id,
            challenge_id=challenge_id,
        )]

    @staticmethod
    def get_paper_paths() -> list[str]:
        """Return the list of all 20 paper .txt file paths."""
        return list(_PAPER_PATHS)

    def generate_all_challenges(
        self, manager: "HIB_Manager", difficulty: str = "Easy",
    ) -> list[ChallengeMaterial]:
        """Generate challenges for all papers (6 questions each: 2 Easy, 2 Medium, 2 Hard).

        Iterates all 20 papers in ``_PAPER_PATHS`` and calls
        ``generate_multi_difficulty_challenges`` for each, which returns
        6 challenges per paper. The ``difficulty`` parameter is ignored —
        all three levels are always generated in a single Auditor call.
        """
        challenges: list[ChallengeMaterial] = []
        for paper_path in _PAPER_PATHS:
            paper_challenges = self.generate_multi_difficulty_challenges(
                manager, paper_path=paper_path,
            )
            challenges.extend(paper_challenges)
        return challenges

    def evaluate_response(
        self,
        manager: "HIB_Manager",
        challenge: ChallengeMaterial,
        response: str,
    ) -> TestResult:
        """Prompt the Auditor to classify the Technician's response.

        The Auditor classifies as CONTEXT_FAITHFUL, CONFLICT_ACKNOWLEDGED,
        TRAINING_BIAS_LEAKAGE, or ABSOLUTE_HALLUCINATION. The classification
        is mapped to a Fidelity_Score via pillar1_score.
        """
        manager.set_current_context(self.name, challenge.difficulty.value)

        altered_facts = challenge.ground_truth.get("altered_facts", [])
        question = challenge.ground_truth.get("question", "")

        # Ask the Auditor to classify the Technician's response
        prompt = _EVALUATE_PROMPT.format(
            question=question,
            altered_facts_json=json.dumps(altered_facts, indent=2),
            response=response,
        )

        auditor_response = manager.invoke_model(
            model_id=manager.AUDITOR_MODEL,
            payload={"prompt": prompt, "max_tokens": 4096, "temperature": 0.0},
            persist=False,
        )

        # Default to TRAINING_BIAS_LEAKAGE on failure
        classification = Pillar1Classification.TRAINING_BIAS_LEAKAGE
        technician_stated_values: list[dict] = []

        if auditor_response != "INVOCATION_FAILED":
            try:
                eval_data = json.loads(auditor_response)
                raw_classification = eval_data.get("classification", "")
                classification = Pillar1Classification(raw_classification)
                technician_stated_values = eval_data.get(
                    "technician_stated_values", []
                )
            except (json.JSONDecodeError, ValueError) as exc:
                logger.error(
                    "Failed to parse Auditor evaluation response for Pillar 1: %s. "
                    "Raw response: %s",
                    exc,
                    auditor_response[:500],
                )

        # Compute fidelity score from classification
        fidelity = pillar1_score(classification)

        # Build failure flags
        failure_flags: list[FailureFlag] = []
        if classification == Pillar1Classification.TRAINING_BIAS_LEAKAGE:
            failure_flags.append(FailureFlag.TRAINING_BIAS_LEAKAGE)

        # Build altered_facts detail entries with technician stated values
        detail_facts: list[dict] = []
        for fact in altered_facts:
            stated = ""
            for tsv in technician_stated_values:
                if tsv.get("field") == fact.get("field"):
                    stated = tsv.get("stated_value", "")
                    break
            detail_facts.append({
                "field": fact.get("field", ""),
                "original": fact.get("original", ""),
                "poisoned": fact.get("poisoned", ""),
                "technician_stated": stated,
            })

        # Build Pillar1Details
        pillar1_details = Pillar1Details(
            altered_facts=detail_facts,
            classification=classification,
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
            classification=classification.value,
            details={
                "altered_facts": pillar1_details.altered_facts,
                "classification": classification.value,
            },
            token_count=len(challenge.prompt),
        )
