# Perplexity Harness & Quantization Audit

A standardized evaluation harness and audit report for Large Language Model (LLM) perplexity, cross-entropy, and bits-per-byte (BPB) efficiency across varying scales and quantization levels, following the protocol outlined in Chapter 3 of Chip Huyen's *Designing Machine Learning Systems*.

## Project Overview

This repository evaluates the **Qwen2.5** model family (`0.5B`, `1.5B`, and `3B`) to measure the impact of post-training quantization (**FP16, INT8, and INT4 NF4**) using the **WikiText-2 raw** test split.

---

## Repository Structure

```tree
├── notebooks/
│   └── perplexity_audit_colab.ipynb      # Google Colab orchestration notebook
├── src/
│   ├── evaluate.py                       # Core sliding-window evaluation script
│   └── generate_charts.py                # Seaborn/Matplotlib chart generator
├── result/
│   ├── perplexity_audit_results.json     # Empirical results dataset
│   └── charts/                           # Generated evaluation charts (PNG)
├── report/
│   ├── perplexity_audit_report.md        # Detailed audit report (Chapter 3 protocol)
│   └── Perplexity & Quantization Audit Dashboard.html # Interactive web dashboard
└── README.md
```

---

## Key Metrics & Results

| Model | Precision | Perplexity (PPL) | Cross-Entropy (nats) | Bits-per-Byte (BPB) |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-0.5B** | FP16 | 11.52 | 2.4441 | 0.8135 |
| **Qwen2.5-0.5B** | INT8 | 11.58 | 2.4494 | 0.8152 |
| **Qwen2.5-0.5B** | INT4 | 12.82 | 2.5513 | 0.8492 |
| **Qwen2.5-1.5B** | FP16 | 8.17 | 2.1005 | 0.6991 |
| **Qwen2.5-1.5B** | INT8 | 8.22 | 2.1061 | 0.7010 |
| **Qwen2.5-1.5B** | INT4 | 8.73 | 2.1671 | 0.7213 |
| **Qwen2.5-3B** | FP16 | 7.10 | 1.9603 | 0.6525 |
| **Qwen2.5-3B** | INT8 | 7.16 | 1.9690 | 0.6554 |
| **Qwen2.5-3B** | INT4 | 7.49 | 2.0135 | 0.6702 |

---

## Getting Started & Usage

### 0. Clone the Repository
Clone this repository to your local machine to get started:
```bash
git clone https://github.com/Shrey-2828/perplexity-harness.git
cd perplexity-harness
```

### 1. Installation & Dependencies
```bash
pip install transformers datasets accelerate bitsandbytes torch matplotlib seaborn pandas
```

### 2. Run Evaluation Harness
Execute the core evaluation script to generate empirical metrics:
```bash
python src/evaluate.py
```

### 3. Generate Visualizations
Produce individual matplotlib/seaborn charts in `result/charts/`:
```bash
python src/generate_charts.py
```

---

## Detailed Audit Report & Dashboard

For a deeper understanding of the task, methodology, empirical findings, and analysis, please refer to:
- **Detailed Audit Report**: [`report/perplexity_audit_report.md`](report/perplexity_audit_report.md) — Comprehensive write-up following evaluation protocols.
- **Interactive Web Dashboard**: [`report/Perplexity & Quantization Audit Dashboard.html`](report/Perplexity%20&%20Quantization%20Audit%20Dashboard.html) — Open this file in your browser to explore charts and metrics interactively.

---

## References
- Chip Huyen, *Designing Machine Learning Systems* (Chapter 3: Data Engineering & Evaluation Protocol).
- Hugging Face Transformers & Datasets.
- BitsAndBytes (NF4 Quantization).
