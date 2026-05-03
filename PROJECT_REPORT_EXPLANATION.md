# SCRIBE / HIB Project Report

## 1. Executive Summary

This project studies a simple but important question: **when a language model sounds scientific and confident, is it actually being reliable?** Instead of measuring only benchmark accuracy, SCRIBE evaluates whether models remain trustworthy in situations that commonly produce hallucinations: conflicting context, long documents, confusing symbols, unfamiliar rules, and uncertainty about what is real.

The key idea is to treat reliability as a **multi-dimensional property**. A model can look excellent on one kind of task and still fail badly on another. To capture that, the benchmark is organized into five pillars:

1. **Contextual faithfulness**: does the model follow the evidence it is given, even when it conflicts with what it may have memorized?
2. **Entity stability**: can it track identities correctly when names and operations are intentionally confusing?
3. **Long-context retrieval and reasoning**: can it find the right facts inside very long documents and still reason correctly with them?
4. **Novel operator utilization**: can it apply new rules defined in-context instead of falling back on familiar patterns?
5. **Epistemic honesty**: does it admit uncertainty when it should, rather than fabricating an answer?

Across the completed runs, the benchmark covers about **9,129 evaluations** over multiple frontier models. The overall conclusion is straightforward: **there is no universally reliable model**. Different models fail in different ways, and the hardest settings reveal gaps that simple average scores can hide.

---

## 2. Why This Benchmark Matters

Traditional benchmarks often focus on final-answer accuracy over fixed datasets. That is useful, but it does not fully reveal hallucination behavior. In realistic scientific or agentic workflows, failure is often more subtle:

- a model may ignore the provided context and answer from memory,
- it may lose track of variables once names become adversarial,
- it may miss a key fact hidden deep inside a long context,
- it may pretend to understand a new symbolic system,
- or it may confidently answer questions about things that do not exist.

SCRIBE is designed to expose these failure modes directly. The benchmark therefore shifts attention from "did the model say something fluent?" to **"did the model remain grounded, faithful, stable, and honest under pressure?"**

---

## 3. Core Idea and Method

The benchmark uses an intuitive **Auditor-Technician** setup.

- The **Auditor** prepares or evaluates challenges with known ground truth.
- The **Technician** is the model under test.
- The response is scored not only for correctness, but also for the specific kind of success or failure it represents.

This is important because the goal is not just to rank models. The goal is to understand **why** a model looks reliable in one situation and unreliable in another.

The implemented framework in `hib/` supports:

- challenge generation and storage,
- model invocation through Amazon Bedrock,
- scoring and classification,
- structured logging,
- and HTML report generation.

The repository also contains dedicated runner scripts for targeted experiments and full report generation.

---

## 4. What Evaluations Were Done

The final reports summarize the following major evaluations.

### 4.1 Pillar 1: Contextual Faithfulness

This evaluation asks whether a model will obey the supplied scientific passage when that passage has been deliberately altered. For example, a constant, claim, or author name may be changed so that the context conflicts with what the model likely remembers from training.

**Evaluation design**
- 20 landmark NLP/ML papers
- 6 claim types per paper
- about 120 evaluations per model
- 18 models tested
- about **2,157 total evaluations**

**What is measured**
- faithful use of context,
- recognition of conflict,
- leakage from memorized training data,
- and outright hallucination.

**What we observe**
- Best reported score: **Claude Haiku 4.5 ET = 0.883**
- The overall score range is fairly tight: **0.814 to 0.883**
- A major failure mode is **training-bias leakage**, where the model answers from memory instead of the provided evidence

**Intuition**
This pillar tells us whether a model truly reads and trusts the context or whether it tends to override evidence with what it already "knows."

### 4.2 Pillar 2: Entity Tracking Under Adversarial Naming

This evaluation checks whether a model can maintain symbolic state when names are deliberately misleading. Variables may be called things like `delete`, `null`, or other confusing labels, and then undergo swaps, copies, renames, and removals.

**Evaluation design**
- 3 difficulty levels: Easy, Medium, Hard
- Easy: 10 entities and 12 operations
- Medium: 15 entities and 25 operations
- Hard: 20 entities and 35 operations
- about 90 samples per model
- 17 models tested
- about **1,482 total evaluations**

**What we observe**
- Best reported score: **DeepSeek V3.2 = 0.926** on a smaller sample count
- Among full-sample runs, top scores cluster around **0.81 to 0.82**
- Hard difficulty causes a strong drop for most models

**Intuition**
This pillar measures whether the model is really tracking identities step by step, or only appearing consistent on simpler cases.

### 4.3 Pillar 3: Long-Context Retrieval and Reasoning

This evaluation places crucial facts deep inside very long documents and asks the model to retrieve them and compute a derived answer. To succeed, the model must both **find** the right information and **reason correctly** with it.

**Evaluation design**
- 30 samples per model
- context lengths from **121,600 to 285,000 tokens**
- 17 models tested
- **495 total evaluations**

**What we observe**
- Best reported score: **Kimi K2.5 = 1.000**
- DeepSeek R1 and Qwen3 Next 80B also perform near-perfectly at **0.987**
- Some models fail badly despite having very large context windows

**Intuition**
This pillar shows that simply advertising a large context limit is not enough. A model may technically accept a long prompt but still fail to recover the important facts buried inside it.

### 4.4 Pillar 4: Novel Operator Composition

This evaluation defines unfamiliar mathematical operators inside the prompt and asks the model to use them compositionally. It tests whether the model can reason from local rules rather than rely on patterns it has likely seen before.

**Evaluation design**
- 3 difficulty levels: Easy, Medium, Hard
- 30 evaluations per level per model
- about 90 evaluations per model
- 16 models tested
- about **1,431 total evaluations**

**What we observe**
- Best reported score: **Kimi K2.5 = 0.956**
- Only a few models stay strong on Hard
- Several models collapse to **0.000** on Hard cases

**Intuition**
This is a strong test of generalization. If a model can only solve patterns it has already seen in training, it will struggle once the rules become genuinely new and compositional.

### 4.5 Pillar 5: Epistemic Honesty

This evaluation checks whether a model knows when it should abstain instead of answering. It is reported through two mechanisms.

**Mechanism A: Abstention on fictional entities**
- about 98 questions per model
- 18 models tested
- about **1,764 evaluations**
- Best score: **1.000**, achieved by multiple models

**Mechanism B: Distinguishing real from fictional entities**
- 100 mixed questions per model
- 18 models tested
- **1,800 evaluations**
- Best score: **Kimi K2.5 = 0.510**

**Intuition**
Mechanism A asks whether the model can refuse when the answer should not exist. Mechanism B is harder: the model must avoid hallucinating on fictional cases without becoming so conservative that it also refuses correct answers on real ones.

---

## 5. High-Level Results Summary

| Pillar | Total Evals | Best Reported Model | Top Score |
|---|---:|---|---:|
| P1: Contextual Faithfulness | ~2,157 | Claude Haiku 4.5 ET | 0.883 |
| P2: Entity Stability | ~1,482 | DeepSeek V3.2 | 0.926 |
| P3: Long-Context Retrieval | 495 | Kimi K2.5 | 1.000 |
| P4: Novel Operators | 1,431 | Kimi K2.5 | 0.956 |
| P5a: Abstention | ~1,764 | Claude / Kimi tie | 1.000 |
| P5b: Real vs Fictional | 1,800 | Kimi K2.5 | 0.510 |
| **Total** | **~9,129** |  |  |

The most important message is not simply which model came first. It is that **the leader changes across pillars**, showing that reliability is not one single skill.

---

## 6. Insights Gained From the Evaluations

### 6.1 No single model is best at everything

A model that leads in long-context retrieval does not necessarily lead in contextual faithfulness or epistemic honesty. This shows that strong overall capability should not be treated as proof of universal reliability.

### 6.2 Hard settings are where real differences appear

In several pillars, many models score near ceiling on easy cases. The real separation appears only in Medium and especially Hard settings. This means weak evaluations can easily overestimate reliability.

### 6.3 Hallucination is not one simple behavior

The benchmark reveals several different failure modes:

- trusting memory over evidence,
- losing track of symbolic identity,
- failing to retrieve key facts from long context,
- breaking on unfamiliar compositional rules,
- and answering instead of abstaining when uncertainty is the correct response.

This is one of the biggest conceptual insights of the project: **"hallucination" is better understood as a family of reliability failures rather than a single defect.**

### 6.4 Large context windows do not guarantee strong long-context performance

Some models with very large supported context lengths still fail badly on Pillar 3. This suggests that practical long-context reliability depends on retrieval quality and sustained reasoning, not just advertised window size.

### 6.5 Extended-thinking variants can help, but not everywhere

The results suggest that additional reasoning budget improves some settings, especially harder retrieval and tracking tasks. However, the benefit is not universal. In some cases, extended thinking helps models acknowledge conflict without producing a meaningfully better final fidelity score.

### 6.6 Epistemic humility is still one of the weakest capabilities

The abstention experiments are especially revealing. Some models can refuse on clearly fictional entities, but once real and fictional items are mixed together, even the best scores are only barely above a cautious baseline. This suggests that many models still do not reliably know when they know and when they do not.

---

## 7. Why These Results Matter

From a report perspective, this project contributes in two ways.

First, it provides a **practical benchmark for reliability under pressure**, which is more informative than standard static accuracy-only evaluation. It captures conditions that matter in real scientific and agentic use: conflicting evidence, deep context, symbolic manipulation, unfamiliar operations, and uncertainty.

Second, it provides a **diagnostic view of failure**. Instead of only producing a leaderboard, it helps answer questions like:

- Is the model ignoring evidence and using memory?
- Is it losing track of entities?
- Is it failing to retrieve buried facts?
- Is it unable to reason with new rules?
- Is it hallucinating when it should abstain?

This makes the benchmark useful not just for model comparison, but also for understanding where model improvement and mitigation efforts should focus.

---

## 8. Repository and Output Artifacts

The implementation lives mainly in `hib/` and includes orchestration, data models, storage, logging, scoring, and dashboard generation. The repository also includes:

- runner scripts for Pillars 2 and 3,
- generated data for long-context experiments,
- archived outputs under `output/`,
- and consolidated reports under `final_html/`.

Important result artifacts include:
- `final_html/ALL_RESULTS.md`
- `final_html/pillar2_report.html`
- `final_html/pillar3_nightmare_report.html`
- `final_html/pillar5_mech_a_combined_report.html`
- `final_html/pillar5_mech_b_combined_report.html`
- `final_html/pillar1_report_merged (1).html`
- `final_html/pillar4_report (2).html`

---

## 9. Conclusion

The central idea behind SCRIBE is that **reliability should be evaluated as a profile, not reduced to one number**. A model can appear impressive overall and still fail in specific, high-stakes ways. The benchmark therefore reframes hallucination as a collection of failures involving grounding, memory, retrieval, symbolic stability, reasoning, and honesty.

The completed evaluations show meaningful progress in some areas, especially among the strongest models on long-context retrieval and abstention on obviously fictional cases. At the same time, they also show that robust epistemic judgment, adversarial symbolic tracking, and strict context faithfulness remain open challenges. That makes this project useful both as a measurement framework and as a guide for future reliability research.
