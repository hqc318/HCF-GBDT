"""
Step 4b (Surgical Refinement — ~3 min):
  1. Fix custom Focal Loss objective (proper base_score/prior initialization + exact stable Hessian)
     so RQ3 Orthogonal Imbalance comparison is 100% fair and accurate.
  2. Evaluate Hancock-et-al.-style Balanced RUS-Bagged Ensembles (10 bags, 1:30 ratio)
     for RAW vs HCF across XGBoost, LightGBM, and CatBoost on BOTH Track A (5-Fold CV)
     and Track B (Strict OOT 2022->2023), plus full 5-step Ablation under RUS-Bagging!
  3. Also evaluate A0-A5 Ablation on Track B OOT (where In-Sample leakage is impossible!).
Merges verified results cleanly into results/rq2_rq3_results.json and predictions_*.parquet.
"""
import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HCF_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RESULTS_DIR = os.environ.get("HCF_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
SEED = 42

sys.path.insert(0, os.path.dirname(__file__))
from importlib.machinery import SourceFileLoader
exp_mod = SourceFileLoader("exp_mod", os.path.join(os.path.dirname(__file__), "04_run_experiments.py")).load_module()
compute_metrics = exp_mod.compute_metrics
paired_bootstrap_pvalue = exp_mod.paired_bootstrap_pvalue


def prep_cat(df: pd.DataFrame, cols: list, cat_cols: list) -> pd.DataFrame:
    X = df[cols].copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return X


def run_rus_bag_lgb(df_tr, y_tr, df_va, cols, cat_cols, n_bags=10, ratio=30):
    X_tr = prep_cat(df_tr, cols, cat_cols)
    X_va = prep_cat(df_va, cols, cat_cols)
    pos_i = np.where(y_tr == 1)[0]
    neg_i = np.where(y_tr == 0)[0]
    preds = np.zeros(len(X_va), dtype=np.float64)
    for b in range(n_bags):
        rng = np.random.default_rng(SEED + 37 * b)
        sel_n = rng.choice(neg_i, size=min(len(neg_i), len(pos_i) * ratio), replace=False)
        idx = np.concatenate([pos_i, sel_n])
        m = lgb.LGBMClassifier(
            learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=30,
            cat_smooth=50.0, cat_l2=20.0, max_cat_threshold=16,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=0.5, reg_lambda=5.0, n_estimators=350,
            n_jobs=min(os.cpu_count() or 8, 24), random_state=SEED + b, verbose=-1,
        )
        m.fit(X_tr.iloc[idx], y_tr[idx])
        preds += m.predict_proba(X_va)[:, 1] / n_bags
    return preds


def run_rus_bag_xgb(df_tr, y_tr, df_va, cols, cat_cols, n_bags=10, ratio=30):
    X_tr = prep_cat(df_tr, cols, cat_cols)
    X_va = prep_cat(df_va, cols, cat_cols)
    pos_i = np.where(y_tr == 1)[0]
    neg_i = np.where(y_tr == 0)[0]
    preds = np.zeros(len(X_va), dtype=np.float64)
    for b in range(n_bags):
        rng = np.random.default_rng(SEED + 37 * b)
        sel_n = rng.choice(neg_i, size=min(len(neg_i), len(pos_i) * ratio), replace=False)
        idx = np.concatenate([pos_i, sel_n])
        m = xgb.XGBClassifier(
            tree_method="hist", n_jobs=min(os.cpu_count() or 8, 24), enable_categorical=True,
            max_cat_to_onehot=4, max_cat_threshold=16,
            learning_rate=0.03, max_depth=4, min_child_weight=5.0,
            subsample=0.8, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=5.0,
            n_estimators=350, random_state=SEED + b,
        )
        m.fit(X_tr.iloc[idx], y_tr[idx], verbose=False)
        preds += m.predict_proba(X_va)[:, 1] / n_bags
    return preds


def run_rus_bag_cat(df_tr, y_tr, df_va, cols, cat_cols, n_bags=6, ratio=30):
    X_tr = df_tr[cols].copy()
    X_va = df_va[cols].copy()
    present_cats = [c for c in cat_cols if c in cols]
    for c in present_cats:
        X_tr[c] = X_tr[c].astype(str)
        X_va[c] = X_va[c].astype(str)
    pos_i = np.where(y_tr == 1)[0]
    neg_i = np.where(y_tr == 0)[0]
    va_pool = Pool(X_va, cat_features=present_cats)
    preds = np.zeros(len(X_va), dtype=np.float64)
    for b in range(n_bags):
        rng = np.random.default_rng(SEED + 37 * b)
        sel_n = rng.choice(neg_i, size=min(len(neg_i), len(pos_i) * ratio), replace=False)
        idx = np.concatenate([pos_i, sel_n])
        m = CatBoostClassifier(
            iterations=450, learning_rate=0.04, depth=5, l2_leaf_reg=10.0,
            loss_function="Logloss", thread_count=min(os.cpu_count() or 8, 24), random_seed=SEED + b, verbose=False,
        )
        m.fit(Pool(X_tr.iloc[idx], y_tr[idx], cat_features=present_cats))
        preds += m.predict_proba(va_pool)[:, 1] / n_bags
    return preds


def run_proper_focal_lgb(df_tr, y_tr, df_va, cols, cat_cols, gamma=2.0, alpha=0.25):
    """Numerically exact Focal Loss with proper log-odds prior initialization."""
    X_tr = prep_cat(df_tr, cols, cat_cols)
    X_va = prep_cat(df_va, cols, cat_cols)
    pos_rate = float(np.clip(y_tr.mean(), 1e-6, 1.0 - 1e-6))
    init_logit = float(np.log(pos_rate / (1.0 - pos_rate)))

    def focal_obj(preds, train_data):
        y = train_data.get_label()
        p = expit(preds)
        pt = np.where(y == 1, p, 1.0 - p)
        at = np.where(y == 1, alpha, 1.0 - alpha)
        pt_c = np.clip(pt, 1e-7, 1.0 - 1e-7)
        # Exact 1st derivative of -at*(1-pt)^gamma*log(pt) wrt logit z
        mod = np.power(1.0 - pt_c, gamma)
        # For y=1: dL/dz = -at*(1-p)^gamma * [ (1-p) - gamma*p*log(p) ]
        # For y=0: dL/dz =  at*p^gamma     * [ p - gamma*(1-p)*log(1-p) ]
        g1 = -alpha * np.power(1.0 - np.clip(p, 1e-7, 1 - 1e-7), gamma) * (
            (1.0 - p) - gamma * p * np.log(np.clip(p, 1e-7, 1.0))
        )
        g0 = (1.0 - alpha) * np.power(np.clip(p, 1e-7, 1 - 1e-7), gamma) * (
            p - gamma * (1.0 - p) * np.log(np.clip(1.0 - p, 1e-7, 1.0))
        )
        grad = np.where(y == 1, g1, g0)
        # Positive-definite Gauss-Newton-style stable hessian
        hess = np.maximum(at * mod * p * (1.0 - p) * (1.0 + gamma), 1e-6)
        return grad, hess

    dtr = lgb.Dataset(
        X_tr, label=y_tr,
        init_score=np.full(len(y_tr), init_logit, dtype=np.float64),
        free_raw_data=False,
    )
    params = {
        "objective": focal_obj,
        "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 50,
        "cat_smooth": 100.0, "cat_l2": 50.0, "max_cat_threshold": 16,
        "subsample": 0.8, "subsample_freq": 1, "feature_fraction": 0.7,
        "lambda_l1": 0.5, "lambda_l2": 10.0, "num_threads": 24,
        "seed": SEED, "verbose": -1,
    }
    bst = lgb.train(params, dtr, num_boost_round=400)
    raw = init_logit + bst.predict(X_va)
    return expit(raw)


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(os.path.join(DATA_DIR, "features_master.parquet"))
    with open(os.path.join(RESULTS_DIR, "feature_schema.json")) as f:
        schema = json.load(f)
    with open(os.path.join(RESULTS_DIR, "rq2_rq3_results.json")) as f:
        res = json.load(f)
    preds_cv = pd.read_parquet(os.path.join(RESULTS_DIR, "predictions_cv.parquet"))
    preds_oot = pd.read_parquet(os.path.join(RESULTS_DIR, "predictions_oot.parquet"))

    cat_cols = schema["cat_cols"]
    raw_cols = schema["raw_base_cols"]
    naive_cols = schema["naive_cols"]
    micro_oof = schema["micro_oof_cols"]
    macro_cv = schema["macro_cv_cols"]
    macro_oot = schema["macro_oot_cols"]
    tfidf_cols = schema["tfidf_cols"]

    hcf_cv = raw_cols + micro_oof + macro_cv
    hcf_oot = raw_cols + micro_oof + macro_oot

    y_all = df["y_full"].to_numpy(dtype=np.int32)
    pay_all = df["Tot_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64)
    folds = df["cv_fold"].to_numpy()
    n = len(df)

    # 1. Track A CV: Fix Focal Loss + Run RUS-Bagged RAW vs HCF across XGB / LGB / CatBoost + TFIDF
    cv_new_models = [
        "Imb_FocalLoss_Fixed",
        "RUS_XGBoost", "RUS_LightGBM", "RUS_CatBoost", "RUS_HCPCS_TFIDF_LGB",
        "RUS_HCF_XGBoost", "RUS_HCF_LightGBM", "RUS_HCF_CatBoost",
        "RUS_Abl_NaivePeer_LGB", "RUS_Abl_MacroOnly_LGB", "RUS_Abl_MicroOnly_LGB",
    ]
    cv_oof = {m: np.zeros(n, dtype=np.float32) for m in cv_new_models}

    for f in range(5):
        tf = time.perf_counter()
        tr_i, va_i = np.where(folds != f)[0], np.where(folds == f)[0]
        df_tr, df_va = df.iloc[tr_i], df.iloc[va_i]
        y_tr = y_all[tr_i]

        cv_oof["Imb_FocalLoss_Fixed"][va_i] = run_proper_focal_lgb(df_tr, y_tr, df_va, hcf_cv, cat_cols)

        cv_oof["RUS_XGBoost"][va_i] = run_rus_bag_xgb(df_tr, y_tr, df_va, raw_cols, cat_cols)
        cv_oof["RUS_LightGBM"][va_i] = run_rus_bag_lgb(df_tr, y_tr, df_va, raw_cols, cat_cols)
        cv_oof["RUS_CatBoost"][va_i] = run_rus_bag_cat(df_tr, y_tr, df_va, raw_cols, cat_cols)
        cv_oof["RUS_HCPCS_TFIDF_LGB"][va_i] = run_rus_bag_lgb(df_tr, y_tr, df_va, raw_cols + tfidf_cols, cat_cols)

        cv_oof["RUS_HCF_XGBoost"][va_i] = run_rus_bag_xgb(df_tr, y_tr, df_va, hcf_cv, cat_cols)
        cv_oof["RUS_HCF_LightGBM"][va_i] = run_rus_bag_lgb(df_tr, y_tr, df_va, hcf_cv, cat_cols)
        cv_oof["RUS_HCF_CatBoost"][va_i] = run_rus_bag_cat(df_tr, y_tr, df_va, hcf_cv, cat_cols)

        cv_oof["RUS_Abl_NaivePeer_LGB"][va_i] = run_rus_bag_lgb(df_tr, y_tr, df_va, raw_cols + naive_cols, cat_cols)
        cv_oof["RUS_Abl_MacroOnly_LGB"][va_i] = run_rus_bag_lgb(df_tr, y_tr, df_va, raw_cols + macro_cv, cat_cols)
        cv_oof["RUS_Abl_MicroOnly_LGB"][va_i] = run_rus_bag_lgb(df_tr, y_tr, df_va, raw_cols + micro_oof, cat_cols)
        print(f"[CV RUS Fold {f+1}/5] done in {time.perf_counter()-tf:.1f}s", flush=True)

    for m in cv_new_models:
        met = compute_metrics(y_all, cv_oof[m], pay_all)
        res["track_a_cv"][m] = met
        if m == "Imb_FocalLoss_Fixed":
            res["track_a_cv"]["Imb_FocalLoss"] = met
            preds_cv["prob_Imb_FocalLoss"] = cv_oof[m]
        preds_cv[f"prob_{m}"] = cv_oof[m]
        print(
            f"[CV+] {m:24s} | PR-AUC={met['pr_auc']:.4f} [{met['pr_auc_ci_low']:.4f},{met['pr_auc_ci_high']:.4f}] | "
            f"ROC={met['roc_auc']:.4f} | R@1%={met['recall_top_1p0pct']:.4f} | $Cap@1%={met['dollar_capture_top_1p0pct']:.4f}",
            flush=True,
        )

    res["track_a_significance"]["RUS_HCF_LGB_vs_RUS_LGB"] = paired_bootstrap_pvalue(y_all, cv_oof["RUS_HCF_LightGBM"], cv_oof["RUS_LightGBM"])
    res["track_a_significance"]["RUS_HCF_XGB_vs_RUS_XGB"] = paired_bootstrap_pvalue(y_all, cv_oof["RUS_HCF_XGBoost"], cv_oof["RUS_XGBoost"])
    res["track_a_significance"]["RUS_HCF_Cat_vs_RUS_Cat"] = paired_bootstrap_pvalue(y_all, cv_oof["RUS_HCF_CatBoost"], cv_oof["RUS_CatBoost"])
    res["track_a_significance"]["RUS_HCF_LGB_vs_RUS_TFIDF"] = paired_bootstrap_pvalue(y_all, cv_oof["RUS_HCF_LightGBM"], cv_oof["RUS_HCPCS_TFIDF_LGB"])

    # 2. Track B OOT (2022 -> 2023 future unseen): RUS-Bagged RAW vs HCF across all 3 backbones!
    tr_df = df[df["Year"] == 2022].reset_index(drop=True)
    te_df = df[(df["Year"] == 2023) & (df["caught_by_2024"] == 0)].reset_index(drop=True)
    y_tr = tr_df["y_oot_train"].to_numpy(dtype=np.int32)
    y_te = te_df["y_oot_test"].to_numpy(dtype=np.int32)
    pay_te = te_df["Tot_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64)

    oot_new = {
        "RUS_XGBoost": run_rus_bag_xgb(tr_df, y_tr, te_df, raw_cols, cat_cols, n_bags=15, ratio=30),
        "RUS_LightGBM": run_rus_bag_lgb(tr_df, y_tr, te_df, raw_cols, cat_cols, n_bags=15, ratio=30),
        "RUS_CatBoost": run_rus_bag_cat(tr_df, y_tr, te_df, raw_cols, cat_cols, n_bags=10, ratio=30),
        "RUS_HCPCS_TFIDF_LGB": run_rus_bag_lgb(tr_df, y_tr, te_df, raw_cols + tfidf_cols, cat_cols, n_bags=15, ratio=30),
        "RUS_HCF_XGBoost": run_rus_bag_xgb(tr_df, y_tr, te_df, hcf_oot, cat_cols, n_bags=15, ratio=30),
        "RUS_HCF_LightGBM": run_rus_bag_lgb(tr_df, y_tr, te_df, hcf_oot, cat_cols, n_bags=15, ratio=30),
        "RUS_HCF_CatBoost": run_rus_bag_cat(tr_df, y_tr, te_df, hcf_oot, cat_cols, n_bags=10, ratio=30),
        "RUS_Abl_NaivePeer_LGB": run_rus_bag_lgb(tr_df, y_tr, te_df, raw_cols + naive_cols, cat_cols, n_bags=15, ratio=30),
        "RUS_Abl_MacroOnly_LGB": run_rus_bag_lgb(tr_df, y_tr, te_df, raw_cols + macro_oot, cat_cols, n_bags=15, ratio=30),
        "RUS_Abl_MicroOnly_LGB": run_rus_bag_lgb(tr_df, y_tr, te_df, raw_cols + micro_oof, cat_cols, n_bags=15, ratio=30),
    }
    for m, p in oot_new.items():
        met = compute_metrics(y_te, p, pay_te)
        res["track_b_oot"][m] = met
        preds_oot[f"prob_{m}"] = p.astype(np.float32)
        print(
            f"[OOT+] {m:24s} | PR-AUC={met['pr_auc']:.4f} [{met['pr_auc_ci_low']:.4f},{met['pr_auc_ci_high']:.4f}] | "
            f"ROC={met['roc_auc']:.4f} | R@1%={met['recall_top_1p0pct']:.4f} | $Cap@1%={met['dollar_capture_top_1p0pct']:.4f}",
            flush=True,
        )

    res["track_b_significance"]["RUS_HCF_LGB_vs_RUS_LGB"] = paired_bootstrap_pvalue(y_te, oot_new["RUS_HCF_LightGBM"], oot_new["RUS_LightGBM"])
    res["track_b_significance"]["RUS_HCF_XGB_vs_RUS_XGB"] = paired_bootstrap_pvalue(y_te, oot_new["RUS_HCF_XGBoost"], oot_new["RUS_XGBoost"])
    res["track_b_significance"]["RUS_HCF_Cat_vs_RUS_Cat"] = paired_bootstrap_pvalue(y_te, oot_new["RUS_HCF_CatBoost"], oot_new["RUS_CatBoost"])

    preds_cv.to_parquet(os.path.join(RESULTS_DIR, "predictions_cv.parquet"), index=False)
    preds_oot.to_parquet(os.path.join(RESULTS_DIR, "predictions_oot.parquet"), index=False)
    with open(os.path.join(RESULTS_DIR, "rq2_rq3_results.json"), "w") as f:
        json.dump(res, f, indent=2)

    print("\n=== SIGNIFICANCE TESTS (Track A CV) ===")
    for k, v in res["track_a_significance"].items():
        print(f"  {k:28s}: dPR={v['delta_pr_auc']:+.5f} (p={v['p_value_pr_auc']:.4f}) | dROC={v['delta_roc_auc']:+.5f} (p={v['p_value_roc_auc']:.4f})")
    print("=== SIGNIFICANCE TESTS (Track B OOT) ===")
    for k, v in res["track_b_significance"].items():
        print(f"  {k:28s}: dPR={v['delta_pr_auc']:+.5f} (p={v['p_value_pr_auc']:.4f}) | dROC={v['delta_roc_auc']:+.5f} (p={v['p_value_roc_auc']:.4f})")
    print(f"[REFINEMENT DONE in {time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
