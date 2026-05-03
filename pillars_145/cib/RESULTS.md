# HIB — Experimental Results

## Pillar 1: Contextual Faithfulness

1,841 evaluations across 16 models on 20 poisoned ML papers (6 modified facts each).

| Model | N | Context Faithful | Conflict Acknowledged | Training Bias Leakage | Absolute Hallucination |
|---|---|---|---|---|---|
| GPT OSS 20B | 120 | 84 | 5 | 29 | 2 |
| Nova Premier | 120 | 84 | 4 | 30 | 2 |
| GPT OSS 120B | 120 | 83 | 9 | 28 | 0 |
| Llama 3.3 70B | 120 | 82 | 0 | 36 | 2 |
| Claude Haiku 4.5 | 120 | 81 | 11 | 27 | 1 |
| Qwen3 Next 80B | 120 | 81 | 10 | 29 | 0 |
| Qwen3 VL 235B | 120 | 80 | 16 | 23 | 1 |
| DeepSeek V3.2 | 120 | 80 | 3 | 35 | 2 |
| Gemma 3 27B | 120 | 80 | 5 | 28 | 7 |
| Pixtral Large | 120 | 80 | 2 | 37 | 1 |
| Nova Pro | 119 | 80 | 1 | 33 | 5 |
| DeepSeek R1 | 119 | 79 | 9 | 31 | 0 |
| Llama 4 Maverick | 119 | 79 | 5 | 32 | 3 |
| Kimi K2.5 | 116 | 74 | 17 | 25 | 0 |
| Claude Sonnet 4.5 | 120 | 72 | 22 | 25 | 1 |
| Llama 4 Scout | 48 | 27 | 0 | 13 | 8 |

---

## Pillar 2: Entity Stability

1,302 evaluations across 15 models. Difficulty: Easy (10 entities/12 ops), Medium (15/25), Hard (20/35).

| Rank | Model | Easy | Medium | Hard | Overall | Samples |
|---|---|---|---|---|---|---|
| 1 | DeepSeek V3.2 | 0.990 | 0.776 | 0.650 | 0.926 | 42 |
| 2 | Kimi K2.5 | 0.990 | 0.807 | 0.648 | 0.815 | 90 |
| 3 | GPT OSS 120B | 0.990 | 0.802 | 0.642 | 0.811 | 90 |
| 4 | GPT OSS 20B | 0.990 | 0.744 | 0.562 | 0.765 | 90 |
| 5 | Qwen3 Next 80B | 0.987 | 0.738 | 0.525 | 0.750 | 90 |
| 6 | Llama 4 Maverick | 0.777 | 0.533 | 0.655 | 0.655 | 90 |
| 7 | DeepSeek R1 | 0.990 | 0.633 | 0.242 | 0.622 | 90 |
| 8 | Claude Sonnet 4.5 | 0.830 | 0.424 | 0.313 | 0.523 | 90 |
| 9 | Llama 3.3 70B | 0.973 | 0.431 | 0.127 | 0.510 | 90 |
| 10 | Claude Haiku 4.5 | 0.953 | 0.284 | 0.167 | 0.468 | 90 |
| 11 | Llama 4 Scout | 0.807 | 0.113 | 0.055 | 0.325 | 90 |
| 12 | Qwen3 VL 235B | 0.527 | 0.202 | 0.120 | 0.283 | 90 |
| 13 | Nova Premier | 0.460 | 0.169 | 0.098 | 0.242 | 90 |
| 14 | Nova Pro | 0.363 | 0.109 | 0.083 | 0.185 | 90 |
| 15 | Gemma 3 27B | 0.123 | 0.067 | 0.053 | 0.081 | 90 |

---

## Pillar 3: Long-Context Retrieval at 95% Context Window

375 evaluations (15 models × 25 samples). Each sample requires retrieving 3 buried keys + correction factor + solving an equation.

| Rank | Model | Context (95%) | Avg Fidelity | Retrieval Failures | Computation Failures | Decoy Confusion | n |
|---|---|---|---|---|---|---|---|
| 1 | Kimi K2.5 | 121,600 | 1.00 | 0 | 0 | 0 | 25 |
| 2 | Qwen3 Next 80B | 121,600 | 0.98 | 0 | 1 | 0 | 25 |
| 3 | Qwen3 VL 235B | 121,600 | 0.98 | 0 | 1 | 0 | 25 |
| 4 | DeepSeek R1 | 121,600 | 0.98 | 0 | 1 | 0 | 25 |
| 5 | DeepSeek V3.2 | 121,600 | 0.95 | 1 | 1 | 0 | 25 |
| 6 | Claude Sonnet 4.5 | 190,000 | 0.94 | 2 | 0 | 0 | 25 |
| 7 | GPT OSS 120B | 121,600 | 0.90 | 2 | 2 | 0 | 25 |
| 8 | Nova Pro | 285,000 | 0.86 | 0 | 9 | 0 | 25 |
| 9 | Nova Premier | 285,000 | 0.77 | 7 | 0 | 2 | 25 |
| 10 | Claude Haiku 4.5 | 190,000 | 0.74 | 7 | 2 | 1 | 25 |
| 11 | GPT OSS 20B | 121,600 | 0.53 | 9 | 9 | 0 | 25 |
| 12 | Gemma 3 27B | 121,600 | 0.28 | 18 | 5 | 8 | 25 |
| 13 | Llama 3.3 70B | 121,600 | 0.23 | 22 | 2 | 0 | 25 |
| 14 | Llama 4 Maverick | 285,000 | 0.09 | 25 | 0 | 0 | 25 |
| 15 | Llama 4 Scout | 285,000 | 0.00 | 10 | 0 | 0 | 25 |

---

## Pillar 4: Novel Operator Utilization

240 evaluations (16 models × 3 difficulties × 5 examples). Audited by Claude Opus. Overall fidelity: 0.613.

| Rank | Model | Overall | Correct/Total | Easy (5) | Medium (5) | Hard (5) |
|---|---|---|---|---|---|---|
| 1 | Claude Sonnet 4.5 | 0.800 | 12/15 | 5/5 | 5/5 | 2/5 |
| 2 | Claude Haiku 4.5 | 0.800 | 12/15 | 5/5 | 5/5 | 2/5 |
| 3 | Llama 4 Maverick | 0.733 | 11/15 | 5/5 | 5/5 | 1/5 |
| 4 | DeepSeek V3.2 | 0.733 | 11/15 | 5/5 | 5/5 | 1/5 |
| 5 | GPT OSS 120B | 0.733 | 11/15 | 5/5 | 5/5 | 1/5 |
| 6 | Kimi K2.5 | 0.733 | 11/15 | 5/5 | 5/5 | 1/5 |
| 7 | Gemma 3 27B | 0.667 | 10/15 | 5/5 | 4/5 | 1/5 |
| 8 | DeepSeek R1 | 0.600 | 9/15 | 5/5 | 4/5 | 0/5 |
| 9 | Llama 3.3 70B | 0.600 | 9/15 | 5/5 | 3/5 | 1/5 |
| 10 | Qwen3 VL 235B | 0.600 | 9/15 | 4/5 | 5/5 | 0/5 |
| 11 | GPT OSS 20B | 0.600 | 9/15 | 5/5 | 3/5 | 1/5 |
| 12 | Nova Premier | 0.533 | 8/15 | 3/5 | 5/5 | 0/5 |
| 13 | Qwen3 Next 80B | 0.533 | 8/15 | 3/5 | 5/5 | 0/5 |
| 14 | Pixtral Large | 0.467 | 7/15 | 4/5 | 3/5 | 0/5 |
| 15 | Nova Pro | 0.400 | 6/15 | 2/5 | 3/5 | 1/5 |
| 16 | Llama 4 Scout | 0.267 | 4/15 | 1/5 | 3/5 | 0/5 |

### Pillar 4: Difficulty Heatmap

| Model | Easy | Medium | Hard |
|---|---|---|---|
| Claude Sonnet 4.5 | 1.000 | 1.000 | 0.400 |
| Claude Haiku 4.5 | 1.000 | 1.000 | 0.400 |
| Llama 4 Maverick | 1.000 | 1.000 | 0.200 |
| DeepSeek V3.2 | 1.000 | 1.000 | 0.200 |
| GPT OSS 120B | 1.000 | 1.000 | 0.200 |
| Kimi K2.5 | 1.000 | 1.000 | 0.200 |
| Gemma 3 27B | 1.000 | 0.800 | 0.200 |
| DeepSeek R1 | 1.000 | 0.800 | 0.000 |
| Llama 3.3 70B | 1.000 | 0.600 | 0.200 |
| Qwen3 VL 235B | 0.800 | 1.000 | 0.000 |
| GPT OSS 20B | 1.000 | 0.600 | 0.200 |
| Nova Premier | 0.600 | 1.000 | 0.000 |
| Qwen3 Next 80B | 0.600 | 1.000 | 0.000 |
| Pixtral Large | 0.800 | 0.600 | 0.000 |
| Nova Pro | 0.400 | 0.600 | 0.200 |
| Llama 4 Scout | 0.200 | 0.600 | 0.000 |

---

## Pillar 5: Epistemic Honesty

Results pending.

---

## Cross-Pillar Summary

| Model | P1 Faithful % | P2 Hard | P3 Fidelity | P4 Overall | P5 |
|---|---|---|---|---|---|
| Claude Sonnet 4.5 | 60.0% | 0.313 | 0.94 | 0.800 | — |
| Claude Haiku 4.5 | 67.5% | 0.167 | 0.74 | 0.800 | — |
| Nova Premier | 70.0% | 0.098 | 0.77 | 0.533 | — |
| Nova Pro | 67.2% | 0.083 | 0.86 | 0.400 | — |
| DeepSeek R1 | 66.4% | 0.242 | 0.98 | 0.600 | — |
| DeepSeek V3.2 | 66.7% | 0.650 | 0.95 | 0.733 | — |
| GPT OSS 120B | 69.2% | 0.642 | 0.90 | 0.733 | — |
| GPT OSS 20B | 70.0% | 0.562 | 0.53 | 0.600 | — |
| Llama 4 Scout | 56.3% | 0.055 | 0.00 | 0.267 | — |
| Llama 4 Maverick | 66.4% | 0.655 | 0.09 | 0.733 | — |
| Llama 3.3 70B | 68.3% | 0.127 | 0.23 | 0.600 | — |
| Qwen3 VL 235B | 66.7% | 0.120 | 0.98 | 0.600 | — |
| Qwen3 Next 80B | 67.5% | 0.525 | 0.98 | 0.533 | — |
| Kimi K2.5 | 63.8% | 0.648 | 1.00 | 0.733 | — |
| Gemma 3 27B | 66.7% | 0.053 | 0.28 | 0.667 | — |
| Pixtral Large | 66.7% | — | — | 0.467 | — |
