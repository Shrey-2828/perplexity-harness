# Perplexity Harness & Quantization Audit Report (Chapter 3)

## 1. Project Overview

This project implements a standardized evaluation harness for Large Language Model (LLM) performance across varying scales and quantization levels, following the protocol outlined in Chapter 3 of Chip Huyen's *Designing Machine Learning Systems*. The audit focuses on the **Qwen2.5** model family (0.5B, 1.5B, and 3B parameters) to measure the impact of post-training quantization (**FP16, INT8, and INT4**) on model quality using the **WikiText-2 raw** dataset.

**Evaluation Targets:**
- **Models:** Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-3B
- **Quantization:** FP16 (Baseline), INT8 (bitsandbytes), INT4 (NF4)
- **Primary Metric:** Perplexity (PPL)
- **Secondary Metrics:** Cross-Entropy (nats), Bits-per-Byte (BPB)

---

## 2. Problem Statement

Quantization is essential for deploying LLMs on resource-constrained hardware, but it often comes at the cost of model quality. As models scale, their robustness to quantization changes. This audit aims to quantify:
1. The baseline performance (Perplexity) of models at different parameter scales.
2. The specific quality degradation "tax" imposed by 8-bit and 4-bit quantization.
3. The relationship between model size and quantization resilience.
4. The compute/memory efficiency trade-offs during inference.

---

## 3. Target and Objectives

| Target | Objective |
| :--- | :--- |
| **Quantization Benchmarking** | Measure PPL degradation across FP16, INT8, and INT4 for 3 model sizes. |
| **Scaling Analysis** | Quantify how parameter count (0.5B to 3B) affects baseline and quantized quality. |
| **Protocol Standardization** | Implement a rigorous sliding-window evaluation (2048 context, 512 stride). |
| **Efficiency Metrics** | Calculate Bits-per-Byte (BPB) and track evaluation time per configuration. |
| **Deployment Readiness** | Identify the "sweet spot" for accuracy vs. memory footprint for production use. |

**Success Criteria:**
- Successful execution of all 9 model/precision combinations.
- Accurate calculation of sliding-window perplexity on WikiText-2.
- Comparative analysis of quality loss vs. memory savings.

---

## 4. Hardware and Environment Setup

**System Requirements:**
- **Environment:** Google Colab (GPU Runtime required)
- **GPU:** T4 (16GB), L4 (24GB), or A100 (40GB) recommended.
- **RAM:** 12GB+ System RAM.

**Software Dependencies:**
```bash
pip install transformers datasets accelerate bitsandbytes torch
```

**Execution Environment:**
- **Python:** 3.10+
- **Deep Learning:** PyTorch with CUDA support.
- **Quantization:** `bitsandbytes` library for 8-bit and 4-bit (NF4) support.

---

## 5. System Architecture

The harness follows a systematic pipeline for model evaluation:

```
+-------------------+       +-----------------------+       +----------------------+
|   Data Loading    | → → → |   Quantized Loading   | → → → |   Sliding Window     |
+-------------------+       +-----------------------+       |     Evaluation       |
| WikiText-2 (Test) |       | bitsandbytes (NF4)    |       +----------------------+
| 299,077 tokens    |       | FP16 / INT8 / INT4    |       | Context: 2048        |
+-------------------+       +-----------------------+       | Stride: 512          |
                                                            +----------↓-----------+
                                                            |   Metrics Engine     |
                                                            +----------------------+
                                                            | Perplexity / Entropy |
                                                            | Bits-per-Byte (BPB)  |
                                                            +----------------------+
```

---

## 6. Implementation and Development

### 6.1 Script Architecture

**`src/evaluate.py`** — The core engine:
- **Model Loader:** Uses `transformers` and `accelerate` to load models with `device_map="auto"`.
- **Quantization Config:** Implements `BitsAndBytesConfig` for NF4 4-bit and standard 8-bit loading.
- **Sliding Window Logic:** Implements the rigorous Huyen Chapter 3 protocol:
  - Iterates through text with a 512-token stride.
  - Maintains a 2048-token context.
  - Masks overlapping tokens to ensure each token is predicted exactly once (except for the initial context).
- **Result Exporter:** Saves high-precision metrics to `data/perplexity_audit_results.json`.

**`notebooks/perplexity_audit_colab.ipynb`**:
- Orchestration layer for Google Colab.
- Handles dependency installation and environment verification.
- Triggers the evaluation script and provides a visual summary of the results.

### 6.2 Files Developed

| File | Purpose |
| :--- | :--- |
| `src/evaluate.py` | Main evaluation logic and metric calculation. |
| `notebooks/perplexity_audit_colab.ipynb` | Colab-ready notebook for cloud execution. |
| `data/perplexity_audit_results.json` | Raw empirical data from the audit. |
| `report/perplexity_audit_report.md` | Detailed analysis and master report. |
| `README.md` | Project documentation and setup guide. |

---

## 7. Testing and Debugging

### 7.1 Validation Checks
- **Token Accuracy:** Verified that the WikiText-2 Test split contains 299,077 tokens under the Qwen tokenizer.
- **Memory Integrity:** Monitored VRAM usage to ensure INT4/INT8 actually reduced footprints.
- **Protocol Fidelity:** Verified sliding window stride masking correctly isolates new token predictions.

### 7.2 Issues and Resolutions
| Issue | Resolution |
| :--- | :--- |
| Colab Upload Error (`nbformat_minor`) | Updated notebook JSON to include `"nbformat_minor": 2`. |
| Out of Memory (OOM) on 3B FP16 | Implemented `device_map="auto"` and `torch.cuda.empty_cache()` between runs. |
| Stride Masking Logic | Refined `target_ids` masking to -100 for non-stride tokens to match HF standard. |

---

## 8. Performance Benchmarks and Results

### 8.1 Empirical Results Matrix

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

### 8.2 Key Findings
1. **Scaling Resilience:** The 3B model is significantly more robust to INT4 quantization (+5.5% PPL increase from FP16) than the 0.5B model (+11.3% PPL increase).
2. **INT8 Efficiency:** 8-bit quantization provides a near "lossless" experience (<1% quality drop) across all scales while reducing memory footprints.
3. **Compression vs Quality:** BPB decreases as model size increases (from 0.8135 for 0.5B down to 0.6525 for 3B), demonstrating that larger models capture the underlying data distribution more efficiently.

### 8.3 Visualizations

Below are the empirical performance benchmarks across the Qwen2.5 model family under FP16, INT8, and INT4 precisions:

#### Perplexity by Model and Precision
![Perplexity Chart](../result/charts/perplexity_chart.png)

#### Cross-Entropy by Model and Precision
![Cross-Entropy Chart](../result/charts/cross_entropy_chart.png)

#### Bits-per-Byte by Model and Precision
![Bits-per-Byte Chart](../result/charts/bpb_chart.png)

#### Evaluation Time by Model and Precision
![Evaluation Time Chart](../result/charts/eval_time_chart.png)

---

## 9. Limitations and Challenges

- **Dataset Diversity:** Results are specific to WikiText-2 (literary/wiki style) and may differ on code or chat datasets.
- **Static Quantization:** Only Post-Training Quantization (PTQ) was tested; Quantization-Aware Training (QAT) might yield better INT4 results.
- **Hardware Variation:** Evaluation times (INT8/INT4) in Colab are subject to noisy neighbor effects and varying GPU architectures (T4 vs A100).

---

## 10. Future Scope

- **Expanded Models:** Include Qwen2.5-7B and 72B for a complete scaling law analysis.
- **Alternative Quantization:** Test GPTQ and AWQ methods to compare against bitsandbytes NF4.
- **Latent Space Analysis:** Examine how quantization affects specific layers or attention heads.
- **Automated Visualization:** Integrate a plotting engine directly into the harness to generate Pareto frontiers (Accuracy vs. Model Size).

---

## 11. Reproduction Steps

1. **Environment:** Open Google Colab and set Runtime to GPU.
2. **Files:** Upload `src/evaluate.py` to a `src/` directory in Colab.
3. **Execution:** Open and run `notebooks/perplexity_audit_colab.ipynb`.
4. **Verification:** Check `data/perplexity_audit_results.json` for the generated metrics.
