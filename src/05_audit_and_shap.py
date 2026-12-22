"""
Step 5 (RQ4): Real-World Audit Value, High-Volume Specialist False-Positive Protection,
Top-K% Lift & Dollar-Weighted Capture Curves, Global TreeSHAP Attribution,
and Concrete Counterfactual Excess Billing Case Studies.
"""
import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HCF_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RESULTS_DIR = os.environ.get("HCF_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
SEED = 42


def compute_specialist_fpr_protection(master: pd.DataFrame, preds_cv: pd.DataFrame) -> dict:
    """
    Directly close the loop on our Introduction motivation:
    Do traditional models disproportionately false-flag legitimate high-volume / high-complexity specialists
    (e.g., Top-10% payment normal providers, Oncology/Ophthalmology/Orthopedic high-cost specialties),
    and does HCF-GBDT reduce their False Positive Rate (FPR) at the SAME global audit budget (Top 1% / Top 2% / Top 5%)?
    """
    merged = preds_cv.copy()
    merged["Bene_Avg_Risk_Scre"] = master["Bene_Avg_Risk_Scre"].values
    merged["Tot_Benes"] = master["Tot_Benes"].values

    y = merged["y_full"].to_numpy()
    pay = merged["Tot_Mdcr_Pymt_Amt"].to_numpy()
    spec = merged["Rndrng_Prvdr_Type"].astype(str).to_numpy()
    risk = merged["Bene_Avg_Risk_Scre"].to_numpy()

    # Subgroups of legitimate (y==0) providers vulnerable to confounding false alarms:
    p90_pay = float(np.percentile(pay[y == 0], 90))
    p95_pay = float(np.percentile(pay[y == 0], 95))
    p90_risk = float(np.percentile(risk[y == 0], 90))
    high_cost_specs = {
        "Hematology-Oncology", "Medical Oncology", "Ophthalmology",
        "Radiation Oncology", "Nephrology", "Cardiology", "Orthopedic Surgery",
        "Rheumatology", "Retina Specialist",
    }

    subgroups = {
        "All_Normal": (y == 0),
        "Top10pct_HighPayment_Normal": (y == 0) & (pay >= p90_pay),
        "Top5pct_HighPayment_Normal": (y == 0) & (pay >= p95_pay),
        "Top10pct_HighCaseMix_Normal": (y == 0) & (risk >= p90_risk),
        "HighCost_Specialties_Normal": (y == 0) & np.isin(spec, list(high_cost_specs)),
    }

    models_to_compare = [
        "IsolationForest", "LogisticRegression", "RandomForest", "TabularResNet",
        "XGBoost", "LightGBM", "CatBoost", "HCPCS_TFIDF_LGB", "PU_LGB",
        "HCF_XGBoost", "HCF_LightGBM", "HCF_CatBoost",
        "RUS_XGBoost", "RUS_LightGBM", "RUS_CatBoost", "RUS_HCPCS_TFIDF_LGB",
        "RUS_HCF_XGBoost", "RUS_HCF_LightGBM", "RUS_HCF_CatBoost",
    ]
    models_to_compare = [m for m in models_to_compare if f"prob_{m}" in merged.columns]
    out = {
        "thresholds_summary": {
            "p90_pay": round(p90_pay, 2),
            "p95_pay": round(p95_pay, 2),
            "p90_risk": round(p90_risk, 4),
            "subgroup_counts": {k: int(v.sum()) for k, v in subgroups.items()},
        }
    }
    n = len(y)

    # Compare both at fixed Top-1% global audit budget AND at fixed global Recall=40% / 50%
    for budget_pct in [1.0, 2.0, 5.0]:
        k = max(int(round(n * budget_pct / 100.0)), 1)
        bkey = f"top_{str(budget_pct).replace('.', 'p')}pct"
        out[bkey] = {}
        for m in models_to_compare:
            probs = merged[f"prob_{m}"].to_numpy()
            thr = float(np.partition(probs, -k)[-k])
            flagged = probs >= thr
            rec_global = float(flagged[y == 1].mean())
            sub_res = {"global_recall": round(rec_global, 4)}
            for sg_name, sg_mask in subgroups.items():
                sub_res[f"fpr_{sg_name}"] = round(float(flagged[sg_mask].mean()), 5)
            out[bkey][m] = sub_res

    # Also compare at MATCHED Global Recall = 50% (even fairer: who achieves 50% fraud recall with FEWER specialist false alarms?)
    out["matched_recall_50pct"] = {}
    for m in models_to_compare:
        probs = merged[f"prob_{m}"].to_numpy()
        pos_probs = np.sort(probs[y == 1])
        thr = float(pos_probs[len(pos_probs) // 2])  # exact median of positives -> 50% recall
        flagged = probs >= thr
        sub_res = {
            "global_recall": round(float(flagged[y == 1].mean()), 4),
            "global_flag_rate": round(float(flagged.mean()), 5),
        }
        for sg_name, sg_mask in subgroups.items():
            sub_res[f"fpr_{sg_name}"] = round(float(flagged[sg_mask].mean()), 5)
        out["matched_recall_50pct"][m] = sub_res

    # Also compute matched-recall-50% & top-1% FPR protection on strict OOT 2023 test set!
    return out


def compute_oot_specialist_fpr(master: pd.DataFrame, preds_oot: pd.DataFrame) -> dict:
    """Same high-volume legitimate specialist FPR check on the strict prospective OOT 2023 test set."""
    m2023 = master.loc[master["Year"] == 2023, ["Rndrng_NPI", "Bene_Avg_Risk_Scre", "Tot_Benes"]].drop_duplicates("Rndrng_NPI")
    merged = preds_oot.merge(m2023, on="Rndrng_NPI", how="left")
    y = merged["y_oot_test"].to_numpy()
    pay = merged["Tot_Mdcr_Pymt_Amt"].to_numpy()
    spec = merged["Rndrng_Prvdr_Type"].astype(str).to_numpy()
    risk = merged["Bene_Avg_Risk_Scre"].fillna(1.0).to_numpy()

    p90_pay = float(np.percentile(pay[y == 0], 90))
    p95_pay = float(np.percentile(pay[y == 0], 95))
    p90_risk = float(np.percentile(risk[y == 0], 90))
    high_cost_specs = {
        "Hematology-Oncology", "Medical Oncology", "Ophthalmology",
        "Radiation Oncology", "Nephrology", "Cardiology", "Orthopedic Surgery",
        "Rheumatology", "Retina Specialist",
    }
    subgroups = {
        "All_Normal": (y == 0),
        "Top10pct_HighPayment_Normal": (y == 0) & (pay >= p90_pay),
        "Top5pct_HighPayment_Normal": (y == 0) & (pay >= p95_pay),
        "Top10pct_HighCaseMix_Normal": (y == 0) & (risk >= p90_risk),
        "HighCost_Specialties_Normal": (y == 0) & np.isin(spec, list(high_cost_specs)),
    }
    models_to_compare = [
        "IsolationForest", "LogisticRegression", "XGBoost", "LightGBM", "CatBoost",
        "HCF_XGBoost", "HCF_LightGBM", "HCF_CatBoost",
        "RUS_XGBoost", "RUS_LightGBM", "RUS_CatBoost",
        "RUS_HCF_XGBoost", "RUS_HCF_LightGBM", "RUS_HCF_CatBoost",
    ]
    models_to_compare = [m for m in models_to_compare if f"prob_{m}" in merged.columns]
    out = {"top_1p0pct": {}, "matched_recall_50pct": {}}
    n = len(y)
    k = max(int(round(n * 0.01)), 1)
    for m in models_to_compare:
        probs = merged[f"prob_{m}"].to_numpy()
        thr = float(np.partition(probs, -k)[-k])
        flagged = probs >= thr
        out["top_1p0pct"][m] = {"global_recall": round(float(flagged[y == 1].mean()), 4)}
        for sg_name, sg_mask in subgroups.items():
            out["top_1p0pct"][m][f"fpr_{sg_name}"] = round(float(flagged[sg_mask].mean()), 5)

        pos_probs = np.sort(probs[y == 1])
        thr50 = float(pos_probs[len(pos_probs) // 2])
        fl50 = probs >= thr50
        out["matched_recall_50pct"][m] = {
            "global_recall": round(float(fl50[y == 1].mean()), 4),
            "global_flag_rate": round(float(fl50.mean()), 5),
        }
        for sg_name, sg_mask in subgroups.items():
            out["matched_recall_50pct"][m][f"fpr_{sg_name}"] = round(float(fl50[sg_mask].mean()), 5)
    return out


def compute_capture_curves(preds_cv: pd.DataFrame, preds_oot: pd.DataFrame) -> dict:
    """Compute fine-grained Top-K% Audit Recall, Lift, and Dollar-Weighted Fraud Capture curves."""
    pcts = [0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0]
    models = [
        "IsolationForest", "LogisticRegression", "RandomForest", "TabularResNet",
        "LightGBM", "XGBoost", "CatBoost", "HCPCS_TFIDF_LGB", "PU_LGB",
        "HCF_LightGBM", "HCF_XGBoost", "HCF_CatBoost",
        "RUS_LightGBM", "RUS_XGBoost", "RUS_CatBoost", "RUS_HCPCS_TFIDF_LGB",
        "RUS_HCF_LightGBM", "RUS_HCF_XGBoost", "RUS_HCF_CatBoost",
    ]

    curves = {"pcts": pcts, "cv": {}, "oot": {}}
    for tag, df_p, y_col in [("cv", preds_cv, "y_full"), ("oot", preds_oot, "y_oot_test")]:
        y = df_p[y_col].to_numpy()
        pay = df_p["Tot_Mdcr_Pymt_Amt"].to_numpy()
        tot_pos = max(int(y.sum()), 1)
        tot_pos_pay = max(float(pay[y == 1].sum()), 1.0)
        n = len(y)
        for m in models:
            col = f"prob_{m}"
            if col not in df_p.columns:
                continue
            order = np.argsort(-df_p[col].to_numpy())
            recs, lifts, dols = [], [], []
            for p in pcts:
                k = max(int(round(n * p / 100.0)), 1)
                idx = order[:k]
                r = float(y[idx].sum()) / tot_pos
                l = r / (p / 100.0)
                d = float(pay[idx][y[idx] == 1].sum()) / tot_pos_pay
                recs.append(round(r, 4))
                lifts.append(round(l, 2))
                dols.append(round(d, 4))
            curves[tag][m] = {"recall": recs, "lift": lifts, "dollar_capture": dols}
    return curves


def compute_shap_and_cases(master: pd.DataFrame, preds_cv: pd.DataFrame, schema: dict) -> dict:
    """
    Train a clean fold-0 HCF-XGBoost model on folds 1..4 and run exact TreeSHAP on a stratified
    sample of fold 0 (all positives + 8,000 normal providers), plus extract concrete real-world
    case studies:
      1. High-risk LEIE-excluded fraudsters caught by HCF-XGBoost with large counterfactual excess billing
      2. High-volume legitimate specialists (e.g., Oncology/Ophthalmology) falsely ranked high by Vanilla XGBoost
         but properly deprioritized (protected) by HCF-XGBoost!
    """
    t0 = time.perf_counter()
    cat_cols = schema["cat_cols"]
    hcf_cols = schema["raw_base_cols"] + schema["micro_oof_cols"] + schema["macro_cv_cols"]

    tr_mask = (master["cv_fold"] != 0).to_numpy()
    va_mask = (master["cv_fold"] == 0).to_numpy()

    X_all = master[hcf_cols].copy()
    for c in cat_cols:
        X_all[c] = X_all[c].astype("category")
    y_all = master["y_full"].to_numpy(dtype=np.int32)

    m = xgb.XGBClassifier(
        tree_method="hist", n_jobs=min(os.cpu_count() or 8, 24), enable_categorical=True,
        max_cat_to_onehot=4, max_cat_threshold=16,
        learning_rate=0.03, max_depth=4, min_child_weight=5.0,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=10.0,
        n_estimators=500, random_state=SEED,
    )
    m.fit(X_all.loc[tr_mask], y_all[tr_mask], verbose=False)

    # Stratified sample from fold 0: all fold-0 positives + 8,000 random fold-0 normals
    va_idx = np.where(va_mask)[0]
    va_pos = va_idx[y_all[va_idx] == 1]
    va_neg = va_idx[y_all[va_idx] == 0]
    rng = np.random.default_rng(SEED)
    va_neg_s = rng.choice(va_neg, size=min(len(va_neg), 8000), replace=False)
    shap_idx = np.concatenate([va_pos, va_neg_s])

    X_shap = X_all.iloc[shap_idx]
    # Native XGBoost exact TreeSHAP via pred_contribs=True (supports native categorical splits cleanly!)
    d_shap = xgb.DMatrix(X_shap, enable_categorical=True)
    contribs = m.get_booster().predict(d_shap, pred_contribs=True)
    sv = contribs[:, :-1]
    base_val = float(contribs[0, -1])

    # Global mean(|SHAP|) importance across all features & grouped by feature family
    mean_abs = np.abs(sv).mean(axis=0)
    feat_imp = pd.DataFrame({
        "feature": hcf_cols,
        "mean_abs_shap": mean_abs,
        "group": [
            "Micro-CF" if f.startswith("micro_")
            else ("Macro-CF" if f.startswith("macro_")
                  else ("Case-Mix" if (f.startswith("Bene_") or f.startswith("bene_")) else "Raw-Billing"))
            for f in hcf_cols
        ],
    }).sort_values("mean_abs_shap", ascending=False)

    group_share = feat_imp.groupby("group")["mean_abs_shap"].sum()
    group_share_pct = (100.0 * group_share / group_share.sum()).round(2).to_dict()

    # Save exact SHAP matrix for top 20 features so plot script can draw a crisp plot
    top20_feats = feat_imp["feature"].head(20).tolist()
    top20_idx = [hcf_cols.index(f) for f in top20_feats]
    shap_pack = {
        "features": top20_feats,
        "shap_values": sv[:, top20_idx].astype(np.float32),
        "feature_values": X_shap[top20_feats].apply(lambda s: s.cat.codes if str(s.dtype) == "category" else s).to_numpy(dtype=np.float32),
        "y_sample": y_all[shap_idx],
    }
    np.savez_compressed(os.path.join(RESULTS_DIR, "shap_top20.npz"), **shap_pack)

    # Extract Real Case Studies from full CV table (comparing Vanilla XGBoost vs HCF-XGBoost)
    df_c = master[[
        "Rndrng_NPI", "Year", "Rndrng_Prvdr_Type", "Rndrng_Prvdr_State_Abrvtn",
        "Tot_Benes", "Tot_Srvcs", "Tot_Mdcr_Pymt_Amt", "Tot_Sbmtd_Chrg",
        "Bene_Avg_Risk_Scre", "y_full", "excl_type", "first_excl_date",
        "macro_exp_pay_dollars", "macro_excess_pay_dollars", "macro_res_pay",
        "micro_r_chrg_wmean", "micro_r_spb_wmean", "micro_r_upcode_wmean", "micro_excess_dollars",
    ]].copy()
    df_c["prob_raw_xgb"] = preds_cv["prob_XGBoost"].values
    df_c["prob_hcf_xgb"] = preds_cv["prob_HCF_XGBoost"].values
    df_c["rank_pct_raw"] = 100.0 * (1.0 - df_c["prob_raw_xgb"].rank(pct=True))
    df_c["rank_pct_hcf"] = 100.0 * (1.0 - df_c["prob_hcf_xgb"].rank(pct=True))

    # Case Type 1: Real LEIE fraudsters caught in Top 0.5% by HCF-XGBoost with large rank gain over Vanilla XGBoost
    caught_fraud = df_c[
        (df_c["y_full"] == 1)
        & (df_c["rank_pct_hcf"] <= 0.5)
        & (df_c["macro_excess_pay_dollars"] > 50_000)
        & (df_c["Tot_Mdcr_Pymt_Amt"] > 100_000)
    ].assign(rank_gain=lambda d: d["rank_pct_raw"] - d["rank_pct_hcf"]).sort_values("rank_gain", ascending=False).head(5)

    # Case Type 2: High-volume legitimate specialists (y==0, payment >= $800k)
    # falsely flagged in Top 1% by Vanilla XGBoost, but pushed safely out of Top 5% by HCF-XGBoost!
    protected_spec = df_c[
        (df_c["y_full"] == 0)
        & (df_c["Tot_Mdcr_Pymt_Amt"] >= 800_000)
        & (df_c["rank_pct_raw"] <= 1.0)
        & (df_c["rank_pct_hcf"] >= 5.0)
    ].assign(rank_drop=lambda d: d["rank_pct_hcf"] - d["rank_pct_raw"]).sort_values("rank_drop", ascending=False).head(5)

    # Also compute SHAP waterfall breakdown for the #1 caught fraudster in fold 0
    f0_df = df_c[va_mask].copy()
    f0_fraud = f0_df[(f0_df["y_full"] == 1) & (f0_df["rank_pct_hcf"] <= 0.5) & (f0_df["macro_excess_pay_dollars"] > 50_000)]
    case_waterfall = {}
    if len(f0_fraud) > 0:
        best_row_global_idx = int(f0_fraud.assign(g=lambda d: d["rank_pct_raw"] - d["rank_pct_hcf"]).sort_values("g", ascending=False).index[0])
        pos_in_shap = int(np.where(shap_idx == best_row_global_idx)[0][0])
        row_sv = sv[pos_in_shap]
        top_wf_idx = np.argsort(-np.abs(row_sv))[:10]
        case_waterfall = {
            "provider": df_c.loc[best_row_global_idx].to_dict(),
            "base_value": base_val,
            "top_contributions": [
                {"feature": hcf_cols[i], "shap": round(float(row_sv[i]), 4), "value": str(X_all.iloc[best_row_global_idx, i])}
                for i in top_wf_idx
            ],
        }

    print(f"[SHAP] Done in {time.perf_counter()-t0:.1f}s | Group SHAP share: {group_share_pct}", flush=True)
    return {
        "top20_importance": feat_imp.head(20).to_dict(orient="records"),
        "group_shap_share_pct": group_share_pct,
        "caught_fraud_cases": caught_fraud.to_dict(orient="records"),
        "protected_specialist_cases": protected_spec.to_dict(orient="records"),
        "case_waterfall": case_waterfall,
    }


def main():
    master = pd.read_parquet(os.path.join(DATA_DIR, "features_master.parquet"))
    preds_cv = pd.read_parquet(os.path.join(RESULTS_DIR, "predictions_cv.parquet"))
    preds_oot = pd.read_parquet(os.path.join(RESULTS_DIR, "predictions_oot.parquet"))
    with open(os.path.join(RESULTS_DIR, "feature_schema.json")) as f:
        schema = json.load(f)

    spec_fpr = compute_specialist_fpr_protection(master, preds_cv)
    oot_spec_fpr = compute_oot_specialist_fpr(master, preds_oot)
    curves = compute_capture_curves(preds_cv, preds_oot)
    shap_res = compute_shap_and_cases(master, preds_cv, schema)

    # Also compute dataset distribution stats for Figure 2
    pay = master["Tot_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy()
    y = master["y_full"].to_numpy()
    spec_counts = master.groupby("Rndrng_Prvdr_Type")["y_full"].agg(["count", "sum"]).reset_index()
    spec_counts["rate_pct"] = 100.0 * spec_counts["sum"] / spec_counts["count"]
    top_specs = spec_counts[spec_counts["count"] >= 5000].sort_values("sum", ascending=False).head(10).to_dict(orient="records")

    dist_stats = {
        "pay_percentiles_normal": {str(q): round(float(np.percentile(pay[y == 0], q)), 2) for q in [10, 25, 50, 75, 90, 95, 99]},
        "pay_percentiles_fraud": {str(q): round(float(np.percentile(pay[y == 1], q)), 2) for q in [10, 25, 50, 75, 90, 95, 99]},
        "top10_fraud_specialties": top_specs,
    }

    out = {
        "specialist_fpr_protection": spec_fpr,
        "oot_specialist_fpr_protection": oot_spec_fpr,
        "capture_curves": curves,
        "shap_and_cases": shap_res,
        "distribution_stats": dist_stats,
    }
    out_path = os.path.join(RESULTS_DIR, "rq4_audit_shap.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
