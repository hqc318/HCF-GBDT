# HCF-GBDT: Scalable Big Data Processing and Hierarchical Cross-Fitted Counterfactual Residual Learning for Large-Scale Medicare Fraud Detection

Official reproducible implementation of **HCF-GBDT**, a scalable parallel processing and dual-layer cross-fitted counterfactual residual learning framework for large-scale healthcare insurance fraud detection on official CMS Medicare Part B and HHS-OIG LEIE datasets.

![HCF-GBDT Framework Architecture](figures/fig1_framework_architecture.png)

---

## Overview

Detecting fraudulent billing in tens of millions of medical claims faces two coupled challenges:
1. **Computational bottleneck**: Performing leak-free out-of-fold peer comparisons across ~19.4M procedure-level claim lines (6,405 HCPCS codes × 50+ states) is slow and memory-intensive in single-threaded pipelines.
2. **Clinical confounding**: High-volume legitimate specialists (e.g., oncology, ophthalmology, interventional radiology, vascular surgery) naturally bill hundreds of thousands to over one million USD per year due to complex patient case-mix, overlapping heavily with fraudulent providers in raw payment space and incurring high false-positive rates (FPR).

**HCF-GBDT** addresses both challenges via a two-layer architecture:
- **Micro Claim-Line Layer (Parallel Big Data ETL)**: Combines ZSTD-compressed Apache Parquet columnar storage with a single-pass $O(N)$ fold-subtraction identity ($S^{(-k)}_g = S^{\text{all}}_g - S^{(k)}_g$) in DuckDB and PySpark to compute out-of-fold Empirical Bayes smoothed residuals ($\lambda=20$) across 19.42M claim lines, yielding 32 payment-weighted micro residual features.
- **Macro Provider Layer (Cross-Fitted Clinical Debiasing)**: Inspired by Double Machine Learning (DML) cross-fitting, fits out-of-fold regularized LightGBM regressors solely on non-excluded providers using 41 clinical/case-mix covariates (patient count, HCC risk score, 25 chronic condition rates, demographics, specialty, state) to estimate legitimate expected billing and extract 13 orthogonal provider-level residuals.
- **Model-Agnostic Downstream Fusion**: Concatenates the 45 dual-layer counterfactual residuals with 61 base clinical features (106 dimensions total) as a plug-and-play enhancement for XGBoost, LightGBM, and CatBoost (under both standard LogLoss and 1:30 Random Undersampling Bagging).

---

## Repository Structure

```text
HCF-GBDT/
├── src/
│   ├── 01_download_and_inspect.py    # Automated CMS Part B & HHS-OIG LEIE download + ZSTD Parquet conversion
│   ├── 02_etl_benchmark.py           # Isolated multi-engine parallel ETL benchmark (Pandas vs DuckDB vs PySpark)
│   ├── 03_build_features.py          # Leak-free NPI-grouped splits + Micro EB & Macro cross-fitted residuals
│   ├── 04_run_experiments.py         # Dual-track evaluation (5-fold Group CV & prospective 2022->2023 OOT)
│   ├── 04b_refine_rus_and_focal.py   # Orthogonal imbalance strategy suite (RUS-Bagging, Focal Loss, weighting)
│   ├── 05_audit_and_shap.py          # Specialist FPR analysis, dollar capture curves, exact TreeSHAP & cases
│   └── 06_plot_figures.py            # Reproducible 300-DPI figure generation script (Figures 2-8)
├── results/                          # Lightweight aggregated benchmark & evaluation summary JSONs (~140 KB)
├── figures/                          # Framework architecture and experimental figures (PNG)
├── requirements.txt                  # Python dependencies
├── run_all.sh                        # End-to-end reproduction script
├── .gitignore
└── LICENSE
```

> **Note on Datasets**: Raw CMS Medicare Part B CSV/Parquet files (~7.2 GB) and full per-provider prediction parquet files (~548 MB) are intentionally excluded from Git tracking. Running `src/01_download_and_inspect.py` fetches all required public federal datasets directly from official CMS and HHS-OIG endpoints.

---

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/hqc318/HCF-GBDT.git
cd HCF-GBDT
pip install -r requirements.txt
```

- **Optional for PySpark ETL benchmarking (`02_etl_benchmark.py`)**: OpenJDK 17+ with `JAVA_HOME` configured in your environment.
- **Optional for Tabular ResNet baseline (`04_run_experiments.py`)**: CUDA-enabled PyTorch (automatically falls back to CPU if no GPU is available).
- **Custom paths**: Override default directories via environment variables `HCF_DATA_DIR`, `HCF_RESULTS_DIR`, and `HCF_FIG_DIR` if desired.

---

## Reproducing All Experiments

Run the full pipeline end-to-end:

```bash
bash run_all.sh
```

Or execute each stage step-by-step:

```bash
# 1. Download official 2022-2023 CMS Part B & HHS-OIG LEIE datasets and convert to ZSTD Parquet
python src/01_download_and_inspect.py

# 2. Run isolated multi-engine parallel ETL benchmark (Pandas vs DuckDB vs PySpark)
python src/02_etl_benchmark.py

# 3. Build leak-free NPI-grouped splits and 106-dim HCF dual-layer residual features
python src/03_build_features.py

# 4. Run 5-fold Group CV and prospective 2022->2023 OOT experiments (17 models + paired Bootstrap tests)
python src/04_run_experiments.py
python src/04b_refine_rus_and_focal.py

# 5. Compute specialist FPR protection, dollar capture curves, and exact TreeSHAP attribution
python src/05_audit_and_shap.py

# 6. Regenerate all experimental figures (Figures 2-8)
python src/06_plot_figures.py
```

---

## Key Experimental Summary

Evaluated on 2022–2023 CMS Medicare Part B (19,416,074 claim lines; 2,489,633 provider-years; 759 confirmed LEIE exclusions under strict causal time-window labeling) across both **5-fold NPI-grouped CV** and **zero-overlap prospective out-of-time (2022→2023)** protocols:

| Model | 5-Fold PR-AUC | 5-Fold ROC-AUC | OOT ROC-AUC | OOT Dollar Cap@1% | High-Cost Specialist FPR (@50% Recall) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest | 0.0006 | 0.6186 | 0.6254 | 43.31%* | 31.27% |
| Tabular ResNet | 0.0011 | 0.7119 | 0.7248 | 6.28% | 16.24% |
| XGBoost (Raw + Clinical) | 0.0024 | 0.7780 | 0.7319 | 4.50% | 8.77% |
| **HCF-XGBoost (Ours)** | **0.0037** | **0.7857** | 0.7330 | 13.06% | 7.66% |
| RUS-LightGBM (Raw 1:30) | 0.0025 | 0.7901 | 0.7485 | 14.56% | 5.11% |
| RUS-HCPCS-TFIDF + LGB | 0.0025 | 0.7927 | 0.7534 | 13.23% | 4.83% |
| **RUS-HCF-LightGBM (Ours)** | 0.0027 | **0.7981** | 0.7543 | 20.92% | **4.13%** |
| **RUS-HCF-CatBoost (Ours)** | 0.0025 | 0.7776 | **0.7599** | **33.92%** | — |

*\*Isolation Forest flags the absolute highest-billing providers indiscriminately (Recall@1% = 5.11%, Top-5% high-payment legitimate FPR = 76.63%).*

- **Parallel ETL Efficiency**: Single-pass $O(N)$ fold subtraction in DuckDB (32 threads) processes all 19.42M claim lines in **3.18 s** (16.0× faster than single-threaded Pandas, 7.36× core speedup, 8.49 GB peak RSS vs. 23.03 GB for 32-thread PySpark).
- **Interpretability**: Global exact TreeSHAP attributes **30.26%** of predictive power to dual-layer counterfactual residuals (23.54% micro + 6.72% macro), complementing patient case-mix (36.13%) and base provider/billing priors (33.61%).

---

## Data Source & Ethics Compliance

All datasets used in this project are U.S. federal public-domain datasets:
- **CMS Medicare Physician & Other Practitioners (2022–2023)**: De-identified under HIPAA prior to public release by CMS, with claim lines involving fewer than 11 beneficiaries suppressed.
- **HHS-OIG List of Excluded Individuals/Entities (LEIE)**: Public statutory exclusion registry.
- Provider NPIs in the archived summary JSON (`results/rq4_audit_shap.json`) are anonymized (`ANON_*`). Model risk rankings are intended strictly as decision-support prioritization signals for human audit review.

---

## License

This project is released under the [MIT License](LICENSE).
