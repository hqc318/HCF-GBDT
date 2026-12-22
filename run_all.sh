#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproducible pipeline for HCF-GBDT
echo "[1/6] Downloading CMS Part B & HHS-OIG LEIE datasets and converting to Parquet..."
python src/01_download_and_inspect.py

echo "[2/6] Running multi-engine parallel ETL benchmark (Pandas / DuckDB / PySpark)..."
python src/02_etl_benchmark.py

echo "[3/6] Building leak-free NPI-grouped splits & dual-layer counterfactual residual features..."
python src/03_build_features.py

echo "[4/6] Running 5-fold Group CV & prospective 2022->2023 OOT experiments..."
python src/04_run_experiments.py
python src/04b_refine_rus_and_focal.py

echo "[5/6] Computing specialist FPR protection, dollar capture curves & exact TreeSHAP..."
python src/05_audit_and_shap.py

echo "[6/6] Generating 300-DPI experimental figures..."
python src/06_plot_figures.py

echo "All stages completed successfully."
