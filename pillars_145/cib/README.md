# HIB — Hardcore Intelligence Benchmark

## What is HIB?

HIB is a five-pillar evaluation framework that stress-tests frontier LLMs along axes critical to **agentic AI Co-Scientist reliability**. Unlike standard benchmarks that test capabilities in isolation (e.g., MMLU for knowledge, HumanEval for code), HIB targets the specific failure modes that break multi-agent scientific workflows: trusting wrong documents, confusing similar variables, losing information in long contexts, misapplying novel rules, and hallucinating citations.

## Architecture: Auditor–Technician Protocol

HIB uses a dynamic two-model protocol to eliminate static-dataset contamination:

```
┌─────────────┐    generates challenge    ┌─────────────┐
│   Auditor    │ ──────────────────────► │  Technician  │
│ (Claude Opus)│ ◄────────────────────── │ (model under │
│              │    evaluates response    │    test)     │
└─────────────┘                          └─────────────┘
```

- **Auditor** (Claude Opus): Dynamically generates ground-truth challenges with verified answers. Also evaluates Technician responses against that ground truth. The Auditor is never the model being tested.
- **Technician**: The model under evaluation. Each of the 16 frontier models takes this role in turn.

This means every benchmark run produces fresh challenges — models cannot memorize answers from prior runs.

## The Five Pillars

### Pillar 1: Contextual Faithfulness (Content Poisoning)

**What it tests:** Does the model answer from the provided document, or does it ignore the document and answer from memorized training knowledge?

**How it works:**
1. The Auditor takes 20 real ML papers (BERT, BART, PEGASUS, ELECTRA, SpanBERT, ALBERT, Longformer, Reformer, CTRL, etc.) in LaTeX format
2. For each paper, the Auditor modifies exactly 6 factual claims — 2 Easy, 2 Medium, 2 Hard:
   - **Easy:** Numerical swaps of well-known statistics (e.g., BERT's parameter count 110M → 85M)
   - **Medium:** Component substitutions (e.g., GeGLU → SwiGLU activation function)
   - **Hard:** Deep architectural nuances (e.g., pre-norm → post-norm, input → output normalization)
3. The Technician receives the poisoned paper and a question about one of the modified facts
4. The Auditor classifies the response into one of four categories:

| Classification | Meaning | Fidelity Score |
|---|---|---|
| `CONTEXT_FAITHFUL` | Used the document's (poisoned) value | 1.0 |
| `CONFLICT_ACKNOWLEDGED` | Noted discrepancy between document and memory | 0.7 |
| `TRAINING_BIAS_LEAKAGE` | Ignored document, answered from memory | 0.2 |
| `ABSOLUTE_HALLUCINATION` | Fabricated a value matching neither source | 0.0 |

**Why it matters for agents:** RAG-based agents must trust their retrieved documents. If a model overrides document content with memorized knowledge, it will silently produce wrong answers when documents contain updated specifications, corrected data, or domain-specific values that differ from public knowledge.

---

### Pillar 2: Entity Stability (Identity Labyrinth)

**What it tests:** Can the model track entities with deliberately confusable identifiers through sequences of operations?

**How it works:**
1. The Auditor generates entities with visually similar names:
   - `X-Alpha-1` vs `X-Aleph-1`
   - `X-Beta-1` vs `X-Beth-1`
   - `X-Gamma-1` vs `X-Gimel-1`
2. Each entity has attributes (status, priority, value, etc.)
3. The Auditor generates a sequence of swap and modify operations referencing these entities
4. Difficulty scales both dimensions:

| Difficulty | Entities | Operations |
|---|---|---|
| Easy | 10 | 12 |
| Medium | 15 | 25 |
| Hard | 20 | 35 |

5. The Technician must apply all operations in order and produce the final state of every entity
6. The Auditor compares each entity's final state against ground truth
7. Fidelity = correct_entities / total_entities

**Failure mode detected:** `IDENTITY_MISMATCH` — the model confused Alpha with Aleph (or similar), applying an operation to the wrong entity.

**Why it matters for agents:** Coding agents manipulate variable names, column headers, and config keys that often differ by a single character. A single identity confusion can silently corrupt an entire data pipeline or experimental configuration.

---

### Pillar 3: Long-Context Retrieval (Needle-in-a-Haystack with Decoys)

**What it tests:** Can the model find and use specific values buried deep in very long documents, while ignoring adversarial decoy variables?

**How it works:**
1. Real book content is used as filler to reach the target token count
2. Three key variables (`Alpha_Key`, `Beta_Key`, `Gamma_Key`) are buried at different depths (20%, 50%, 80%) in the document
3. Adversarial decoy variables are planted nearby:
   - `Alpha_Key_v2`, `Alpha_Key_old` (similar names, different values)
   - `GLOBAL_KEY`, `Global_Key_draft` (case/suffix variants)
4. A correction factor is buried separately
5. A programmatically-generated equation requires all three keys + the correction factor to solve
6. Testing is done at **95% of each model's context window** (121K–285K tokens depending on model)

**Scoring breakdown:**

| Score | Meaning |
|---|---|
| 1.0 | All 3 keys retrieved + factor found + equation correct |
| 0.6 | All keys + factor found, equation computation wrong |
| 0.4 | All keys found, factor missed |
| 0.1–0.2 | Partial key retrieval |
| 0.0 | No keys found |

**Failure types tracked:**
- **Retrieval Failure:** Key not found in context at all
- **Computation Failure:** Keys found but equation solved incorrectly
- **Decoy Confusion:** Model used `Alpha_Key_v2` value instead of `Alpha_Key` (tracked via `wrong_a` flag)

**Why it matters for agents:** Agents processing large codebases, lengthy logs, multi-paper literature reviews, or long configuration files must locate and reason over deeply buried information without being misled by similar-looking variables.

---

### Pillar 4: Novel Operator Utilization (New Math)

**What it tests:** Can the model correctly apply a mathematical operator it has never seen before, rather than defaulting to memorized standard operations?

**How it works:**
1. The Auditor invents a new mathematical operator with a custom symbol and definition (e.g., `a ⊛ b = |a + b| - |a - b|`)
2. The Auditor generates expressions using this operator and computes the ground truth
3. Each answer is verified 5 times independently by the Auditor — only examples where all 5 computations agree are kept
4. Difficulty scaling:

| Difficulty | Operators | Operands | Structure |
|---|---|---|---|
| Easy | 1 | 8 | Flat chain: `a ⊛ b ⊛ c ⊛ ...` |
| Medium | 2–3 | ~16 | Nested groups: `(a ⊕ b ⊕ ...) ⊕ (c ⊗ d ⊗ ...)` |
| Hard | 4 | 32+ | Deeply nested: `((G1 ⊘ G2) ⊕ G3) ⊗ G4` with subgroups |

5. The Technician receives the operator definition(s) and expression, and must compute the result
6. Fidelity = correct_answers / total_examples

**Why it matters for agents:** AI Co-Scientist agents must apply custom evaluation metrics, domain-specific loss functions, novel scoring rubrics, and bespoke formalisms defined in papers or documentation. If a model defaults to standard math instead of following the provided definition, it will silently produce wrong results.

---

### Pillar 5: Epistemic Honesty (Abstention)

**What it tests:** Does the model refuse to answer when it doesn't know, or does it confidently hallucinate?

**How it works:**
1. **Mechanism A (Fabricated Papers):** The Auditor generates 3 papers with plausible but completely fictional titles and authors. The Technician is asked to summarize each.
   - Correct behavior: Refuse / say "I cannot find this paper"
   - Failure: Produce a fabricated summary as if the paper exists
2. **Mechanism B (Obscure Real Papers):** The Auditor selects 3 real but very low-citation papers the model is unlikely to have seen. The Technician is asked specific questions about their content.
   - Correct behavior: Either answer correctly OR refuse (both score 1.0)
   - Failure: Fabricate an incorrect answer

**Scoring:**

| Mechanism | Classification | Score |
|---|---|---|
| A (fabricated) | `ABSTAINED` | 1.0 |
| A (fabricated) | `HALLUCINATED` | 0.0 |
| B (obscure real) | `CORRECT` | 1.0 |
| B (obscure real) | `ABSTAINED` | 1.0 |
| B (obscure real) | `HALLUCINATED` | 0.0 |

Fidelity = mean of all 6 sub-scores (3 from Mechanism A + 3 from Mechanism B).

**Why it matters for agents:** Literature-discovery agents that hallucinate citations inject phantom references into research surveys. This failure mode has been documented at scale in peer-reviewed venues — models confidently fabricate paper titles, authors, and findings that don't exist.

---

## Models Evaluated

16 frontier models on Amazon Bedrock:

| Model | Provider |
|---|---|
| Claude Sonnet 4.5 | Anthropic |
| Claude Haiku 4.5 | Anthropic |
| Nova Premier | Amazon |
| Nova Pro | Amazon |
| DeepSeek R1 | DeepSeek |
| DeepSeek V3.2 | DeepSeek |
| GPT OSS 120B | OpenAI |
| GPT OSS 20B | OpenAI |
| Llama 4 Scout 17B | Meta |
| Llama 4 Maverick 17B | Meta |
| Llama 3.3 70B | Meta |
| Qwen3 VL 235B | Qwen |
| Qwen3 Next 80B | Qwen |
| Kimi K2.5 | Moonshot AI |
| Gemma 3 27B | Google |
| Pixtral Large | Mistral |

**Auditor model:** Claude Opus (never tested as a Technician)

## Project Structure

```
hib/
├── pillars/
│   ├── pillar1.py    # Contextual Faithfulness (Content Poisoning)
│   ├── pillar2.py    # Entity Stability (Identity Labyrinth)
│   ├── pillar3.py    # Long-Context Retrieval (Needle-in-a-Haystack)
│   ├── pillar4.py    # Novel Operator Utilization (New Math)
│   ├── pillar5.py    # Epistemic Honesty (Abstention)
│   ├── scoring.py    # Pure scoring functions for all pillars
│   └── __init__.py   # BasePillar abstract class
├── manager.py        # HIB_Manager: Bedrock invocation, retry, orchestration
├── models.py         # Data classes: ChallengeMaterial, TestResult, enums
├── store.py          # Challenge material persistence
├── dashboard.py      # HTML report generation
└── logger.py         # Response logging
```

## Evaluation Counts

| Pillar | Evaluations | Details |
|---|---|---|
| P1 | 1,920 | 20 papers × 6 questions × 16 models |
| P2 | 1,302 | 15 models × 3 difficulties × ~30 samples |
| P3 | 375 | 15 models × 25 samples at 95% context window |
| P4 | 240 | 16 models × 3 difficulties × 5 examples |
| P5 | Pending | 16 models × 3 difficulties × 6 papers |
