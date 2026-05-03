# SCRIBE / HIB Project Documentation

## 1) Project Idea (from the PDF)
This project implements **SCRIBE** (Systematic Co-Scientist Reliability and Inference Benchmark), a five-pillar benchmark for evaluating reliability of frontier LLMs in agentic scientific workflows.

Source idea document:
- `../Formatting_Instructions_For_NeurIPS_2025 (2) (1).pdf` (3 pages, created March 21, 2026)

Core thesis from the PDF:
- Standard static benchmarks are insufficient for reliability testing.
- A dynamic **Auditor–Technician** setup is used:
  - Auditor generates fresh, ground-truth challenges and evaluates responses.
  - Technician (model under test) solves the challenge.
- Five reliability pillars are tested:
  1. Contextual faithfulness
  2. Long-context retrieval
  3. Entity stability
  4. Novel operator utilization
  5. Epistemic honesty

---

## 2) What Has Been Implemented

### 2.1 Core benchmark framework
Implemented in `hib/`:
- `hib/manager.py`: central orchestration, Bedrock invocation, retry/backoff, model routing
- `hib/models.py`: challenge/result/log dataclasses and serialization
- `hib/store.py`: challenge/result persistence
- `hib/logger.py`: structured logging
- `hib/dashboard.py`: HTML report generation
- `hib/pillars/pillar2.py`, `hib/pillars/pillar3.py`, `hib/pillars/scoring.py`

### 2.2 Pillar-specific execution scripts
Top-level scripts for full and targeted runs:
- `run_pillar2_full.py`
- `run_pillar2_all_models.py`
- `run_pillar2_medium.py`
- `run_pillar2_hard.py`
- `run_pillar2_smoke.py`
- `run_pillar3_full.py`
- `run_pillar3_30samples.py`
- `run_pillar3_extended_thinking.py`
- `run_pillar3_hard_test.py`
- `run_pillar3_pipeline_check.py`
- `run_pillar3_deepseek_debug.py`

### 2.3 Data generation utilities
- `generate_synthetic_data.py`
- `generate_jumbled_data.py`

### 2.4 Pillars 1/4/5 implementation package
A dedicated subproject exists at:
- `pillars_145/cib/`

It includes runners, tests, and supporting benchmark code for additional pillars and reports.

### 2.5 Tests
Test suite exists under:
- `tests/`
- `pillars_145/cib/tests/`

Dependency file:
- `requirements.txt` (`boto3`, `matplotlib`, `hypothesis`, `pytest`, `beautifulsoup4`, `dataclasses-json`)

---

## 3) Data and Output Artifacts

### 3.1 Input data
Main data folders:
- `data/pillar_3/` (book-content JSON files)
- `data/pillar_3_synthetic/`
- `data/pillar_3_jumbled/`

### 3.2 Output runs
Generated runs are stored in `output/`, including:
- `output/pillar2_full/`
- `output/pillar3_30samples/`
- `output/pillar3_extended_thinking/`
- plus smoke/debug/demo runs

Each run typically contains:
- `challenges/`
- `raw_outputs/`
- `results/`
- optional summaries/logs

### 3.3 Final reports
Consolidated report artifacts are available in:
- `final_html/`

Important files:
- `final_html/ALL_RESULTS.md` (cross-pillar summary)
- `final_html/pillar2_report.html`
- `final_html/pillar3_nightmare_report.html`
- `final_html/pillar5_mech_a_combined_report.html`
- `final_html/pillar5_mech_b_combined_report.html`
- `final_html/pillar1_report_merged (1).html`
- `final_html/pillar4_report (2).html`

---

## 4) What Was Done Experimentally (Summary)
Using the consolidated results (`final_html/ALL_RESULTS.md`, dated March 20, 2026):

- **Total evaluated scale:** ~9,129 evaluations across all reported pillars/mechanisms
- **P1 (Training Bias / Contextual Faithfulness):** top score 0.883 (Claude Haiku 4.5 ET)
- **P2 (Entity Stability):** top score 0.926 (DeepSeek V3.2; lower sample count than others)
- **P3 (Long Context):** top score 1.000 (Kimi K2.5)
- **P4 (Novel Operators):** top score 0.956 (Kimi K2.5)
- **P5a (Abstention on fictional entities):** several models reached 1.000 abstention
- **P5b (real vs fictional mix):** best score 0.510 (Kimi K2.5), indicating this is still difficult

High-level observation from completed runs:
- No single model dominates every pillar.
- Performance specialization is strong by failure mode.
- Extended-thinking variants help in some pillars, but gains are not uniform.

---

## 5) Current Project State
- The benchmark idea in the PDF has been translated into runnable code, data generation, and report generation.
- Large-scale multi-model runs have been executed and archived under `output/`.
- Consolidated HTML/Markdown reports have been produced under `final_html/`.
- The repository contains both:
  - a main benchmark framework (`hib/` + top-level runners), and
  - an additional focused package for pillars 1/4/5 (`pillars_145/cib/`).

---

## 6) How to Reproduce / Continue

### 6.1 Environment
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure AWS credentials/profile for Bedrock access.

### 6.2 Run selected benchmarks
Examples:
```bash
python run_pillar2_full.py
python run_pillar3_full.py
python run_pillar3_30samples.py
```

### 6.3 Generate/inspect reports
- Use existing report scripts (e.g., `generate_pillar2_report.py`) and inspect outputs in `final_html/`.
- For full summary, start with `final_html/ALL_RESULTS.md`.

---

## 7) Notes
- The PDF filename appears generic ("Formatting Instructions..."), but its content is the SCRIBE abstract/method and key findings.
- The workspace also contains a macOS archive metadata folder (`__MACOSX/`) that is not part of benchmark logic.
