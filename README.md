# Hallucination Detection and Reduction

## 6) How to Reproduce / Continue

### 6.1 Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure AWS credentials/profile for Bedrock access.

### 6.2 Run selected benchmarks

Examples:

```bash
python run_pillar2_full.py
python run_pillar3_full.py
python run_pillar3_30samples.py
```

### 6.3 Generate/inspect reports

Use existing report scripts (e.g., `generate_pillar2_report.py`) and inspect outputs in `final_html/`.

