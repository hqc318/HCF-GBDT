"""
Step 4 (RQ2 & RQ3): Dual-Track Main Benchmark, Core Ablation, Orthogonal Imbalance Study,
and Hyperparameter Sensitivity Analysis.
  - Track A: 5-Fold StratifiedGroupKFold (grouped strictly by Rndrng_NPI, ~2.3M provider-years)
  - Track B: Strict Prospective Out-of-Time (Train on 2022 labels known by end of 2023 ->
             Test on 2023 brand-new future exclusions caught in 2024-2026)
Saves:
  - results/rq2_rq3_results.json
  - results/predictions_cv.parquet
  - results/predictions_oot.parquet
"""
import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import duckdb
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    brier_score_loss,
)
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HCF_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RESULTS_DIR = os.environ.get("HCF_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Import micro residual builder for lambda/K sensitivity
sys.path.insert(0, os.path.dirname(__file__))
from importlib.machinery import SourceFileLoader
feat_mod = SourceFileLoader("feat_mod", os.path.join(os.path.dirname(__file__), "03_build_features.py")).load_module()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, pay_dollars: np.ndarray, n_boot: int = 400) -> dict:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pay_dollars = np.asarray(pay_dollars, dtype=np.float64)

    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))

    # Optimal F1
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    f1s = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
    max_f1 = float(np.max(f1s))

    # Top-K% Audit Recall, Lift, and Dollar-Weighted Fraud Capture
    order = np.argsort(-y_prob)
    n = len(y_true)
    n_pos = max(int(y_true.sum()), 1)
    tot_pos_dollars = max(float(pay_dollars[y_true == 1].sum()), 1.0)

    top_stats = {}
    for pct in [0.5, 1.0, 2.0, 5.0]:
        k = max(int(round(n * pct / 100.0)), 1)
        top_idx = order[:k]
        hits = int(y_true[top_idx].sum())
        r_at_k = hits / n_pos
        lift_at_k = r_at_k / (pct / 100.0)
        dol_cap = float(pay_dollars[top_idx][y_true[top_idx] == 1].sum()) / tot_pos_dollars
        key = str(pct).replace(".", "p")
        top_stats[f"recall_top_{key}pct"] = round(r_at_k, 4)
        top_stats[f"lift_top_{key}pct"] = round(lift_at_k, 2)
        top_stats[f"dollar_capture_top_{key}pct"] = round(dol_cap, 4)

    # Stratified Bootstrap 95% CI on PR-AUC and ROC-AUC
    rng = np.random.default_rng(SEED)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    # Subsample negative bootstrap for speed while keeping exact positive bootstrap variance
    boot_pr, boot_roc = [], []
    # Fast exact-ratio stratified bootstrap (preserve pos/neg counts)
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        # Sample 100k negatives with replacement (variance of 2.3M negatives is negligible vs ~1500 positives)
        bn_size = min(len(neg_idx), 100_000)
        bn = rng.choice(neg_idx, size=bn_size, replace=True)
        # Re-weight negative counts to match exact full prevalence
        scale = len(neg_idx) / bn_size
        yb = np.concatenate([np.ones(len(bp), dtype=np.int32), np.zeros(bn_size, dtype=np.int32)])
        pb = np.concatenate([y_prob[bp], y_prob[bn]])
        wb = np.concatenate([np.ones(len(bp)), np.full(bn_size, scale)])
        boot_pr.append(average_precision_score(yb, pb, sample_weight=wb))
        boot_roc.append(roc_auc_score(yb, pb, sample_weight=wb))

    out = {
        "pr_auc": round(pr_auc, 5),
        "pr_auc_ci_low": round(float(np.percentile(boot_pr, 2.5)), 5),
        "pr_auc_ci_high": round(float(np.percentile(boot_pr, 97.5)), 5),
        "roc_auc": round(roc_auc, 5),
        "roc_auc_ci_low": round(float(np.percentile(boot_roc, 2.5)), 5),
        "roc_auc_ci_high": round(float(np.percentile(boot_roc, 97.5)), 5),
        "max_f1": round(max_f1, 5),
        "brier": round(brier, 6),
        "n_samples": int(n),
        "n_pos": int(y_true.sum()),
    }
    out.update(top_stats)
    return out


def paired_bootstrap_pvalue(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray, n_boot: int = 500) -> dict:
    """Paired bootstrap significance test: H0: metric(A) <= metric(B) vs H1: metric(A) > metric(B)."""
    rng = np.random.default_rng(SEED + 7)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    bn_size = min(len(neg_idx), 100_000)
    scale = len(neg_idx) / bn_size

    diffs_pr, diffs_roc = [], []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=bn_size, replace=True)
        yb = np.concatenate([np.ones(len(bp), dtype=np.int32), np.zeros(bn_size, dtype=np.int32)])
        wb = np.concatenate([np.ones(len(bp)), np.full(bn_size, scale)])
        pa = np.concatenate([prob_a[bp], prob_a[bn]])
        pb = np.concatenate([prob_b[bp], prob_b[bn]])
        diffs_pr.append(average_precision_score(yb, pa, sample_weight=wb) - average_precision_score(yb, pb, sample_weight=wb))
        diffs_roc.append(roc_auc_score(yb, pa, sample_weight=wb) - roc_auc_score(yb, pb, sample_weight=wb))

    diffs_pr = np.asarray(diffs_pr)
    diffs_roc = np.asarray(diffs_roc)
    return {
        "delta_pr_auc": round(float(np.mean(diffs_pr)), 5),
        "p_value_pr_auc": round(float(np.mean(diffs_pr <= 0.0)), 5),
        "delta_roc_auc": round(float(np.mean(diffs_roc)), 5),
        "p_value_roc_auc": round(float(np.mean(diffs_roc <= 0.0)), 5),
    }


# ---------- PyTorch Modern Tabular ResNet-MLP (GPU) ----------
class TabularResNet(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: list, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.embs = nn.ModuleList([
            nn.Embedding(card + 2, min(16, max(4, (card + 1) // 2)))
            for card in cat_cardinalities
        ])
        emb_dim = sum(e.embedding_dim for e in self.embs)
        in_dim = n_num + emb_dim
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_num, x_cat):
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat([x_num] + emb_list, dim=1)
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h).squeeze(-1)


import subprocess

def pick_free_gpu() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        gpus = [(int(l.split(",")[0]), int(l.split(",")[1])) for l in out.strip().splitlines()]
        # Select GPU with the largest available free memory (>= 4 GB), else CPU
        best = max(gpus, key=lambda x: x[1])
        if best[1] >= 4000:
            return f"cuda:{best[0]}"
    except Exception:
        pass
    return "cpu"

FREE_DEVICE = pick_free_gpu()
print(f"[DEVICE] PyTorch TabularResNet using: {FREE_DEVICE}", flush=True)


def fit_predict_tabular_resnet(
    df_tr: pd.DataFrame, y_tr: np.ndarray, df_va: pd.DataFrame, num_cols: list, cat_cols: list,
    epochs: int = 8, batch_size: int = 4096,
) -> np.ndarray:
    device = torch.device(FREE_DEVICE)
    scaler = StandardScaler()
    Xtr_num = np.nan_to_num(df_tr[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Xva_num = np.nan_to_num(df_va[num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Xtr_num = np.clip(scaler.fit_transform(Xtr_num), -10.0, 10.0).astype(np.float32)
    Xva_num = np.clip(scaler.transform(Xva_num), -10.0, 10.0).astype(np.float32)

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    Xtr_cat = (enc.fit_transform(df_tr[cat_cols].astype(str)) + 1).astype(np.int64)
    Xva_cat = (enc.transform(df_va[cat_cols].astype(str)) + 1).astype(np.int64)
    cards = [int(Xtr_cat[:, i].max()) + 1 for i in range(len(cat_cols))]

    # Balanced subsampling per epoch (keep all positives + 20x negatives per epoch so gradient signal is sharp)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    rng = np.random.default_rng(SEED)

    model = TabularResNet(Xtr_num.shape[1], cards, hidden=256, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))

    model.train()
    for ep in range(epochs):
        # Use 150k negatives + all positives repeated 10x per epoch for fast clean convergence
        n_neg_ep = min(len(neg_idx), 180_000)
        sel_neg = rng.choice(neg_idx, size=n_neg_ep, replace=False)
        sel_pos = np.tile(pos_idx, 10)
        idx = np.concatenate([sel_neg, sel_pos])
        rng.shuffle(idx)
        ds = TensorDataset(
            torch.from_numpy(Xtr_num[idx]),
            torch.from_numpy(Xtr_cat[idx]),
            torch.from_numpy(y_tr[idx].astype(np.float32)),
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
        for bx_n, bx_c, by in dl:
            bx_n, bx_c, by = bx_n.to(device), bx_c.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx_n, bx_c)
            loss = loss_fn(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xva_num), 16384):
            bx_n = torch.from_numpy(Xva_num[i:i+16384]).to(device)
            bx_c = torch.from_numpy(Xva_cat[i:i+16384]).to(device)
            preds.append(torch.sigmoid(model(bx_n, bx_c)).cpu().numpy())
    return np.concatenate(preds)


# ---------- Custom Focal Loss for LightGBM (RQ3 Orthogonal Imbalance Comparison) ----------
def make_focal_obj(gamma: float = 2.0, alpha: float = 0.75):
    def focal_loss_lgb(y_true, y_pred):
        p = expit(y_pred)
        # Positive & negative focal gradient / hessian
        pt = np.where(y_true == 1, p, 1.0 - p)
        at = np.where(y_true == 1, alpha, 1.0 - alpha)
        pt_clip = np.clip(pt, 1e-7, 1.0 - 1e-7)
        # Smooth stable approximation of focal gradient & hessian
        w = at * np.power(1.0 - pt_clip, gamma)
        grad = w * (p - y_true) + at * gamma * np.power(1.0 - pt_clip, gamma - 1.0) * p * (1.0 - p) * np.log(pt_clip) * np.where(y_true == 1, -1.0, 1.0)
        hess = np.maximum(w * p * (1.0 - p), 1e-6)
        return grad, hess
    return focal_loss_lgb


def prepare_lgb_df(df: pd.DataFrame, cols: list, cat_cols: list) -> pd.DataFrame:
    X = df[cols].copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return X


def run_lgb_fit_predict(
    df_tr: pd.DataFrame, y_tr: np.ndarray, df_va: pd.DataFrame, y_va: np.ndarray,
    cols: list, cat_cols: list,
    imbalance_mode: str = "none",
    sample_weight_tr: np.ndarray = None,
) -> tuple:
    X_tr = prepare_lgb_df(df_tr, cols, cat_cols)
    X_va = prepare_lgb_df(df_va, cols, cat_cols)

    # Hold out 10% of train (stratified) for early stopping so we NEVER touch val fold!
    rng = np.random.default_rng(SEED)
    pos_i = np.where(y_tr == 1)[0]
    neg_i = np.where(y_tr == 0)[0]
    es_p = rng.choice(pos_i, size=max(int(0.12 * len(pos_i)), 10), replace=False)
    es_n = rng.choice(neg_i, size=int(0.12 * len(neg_i)), replace=False)
    es_mask = np.zeros(len(y_tr), dtype=bool)
    es_mask[es_p] = True
    es_mask[es_n] = True
    tr_mask = ~es_mask

    base_params = {
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 50,
        "cat_smooth": 100.0,
        "cat_l2": 50.0,
        "max_cat_threshold": 16,
        "min_data_per_group": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 10.0,
        "n_estimators": 700,
        "n_jobs": min(os.cpu_count() or 8, 24),
        "random_state": SEED,
        "verbose": -1,
    }

    if imbalance_mode == "rus_bag":
        # 5-bag Random Undersampling Ensemble (1:30 ratio, per Hancock et al. 2024)
        preds = np.zeros(len(X_va), dtype=np.float64)
        pos_tr = np.where(y_tr[tr_mask] == 1)[0]
        neg_tr = np.where(y_tr[tr_mask] == 0)[0]
        tr_indices = np.where(tr_mask)[0]
        for b in range(5):
            r_b = np.random.default_rng(SEED + 100 * b)
            n_neg_sub = min(len(neg_tr), len(pos_tr) * 30)
            sel_n = r_b.choice(neg_tr, size=n_neg_sub, replace=False)
            bag_idx = tr_indices[np.concatenate([pos_tr, sel_n])]
            m = lgb.LGBMClassifier(**{**base_params, "min_child_samples": 20, "random_state": SEED + b, "objective": "binary"})
            m.fit(
                X_tr.iloc[bag_idx], y_tr[bag_idx],
                eval_set=[(X_tr.iloc[es_mask], y_tr[es_mask])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            preds += m.predict_proba(X_va)[:, 1] / 5.0
        return preds, None

    if imbalance_mode == "focal":
        params = {**base_params, "objective": make_focal_obj(gamma=2.0, alpha=0.75)}
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr.iloc[tr_mask], y_tr[tr_mask],
            eval_set=[(X_tr.iloc[es_mask], y_tr[es_mask])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        raw_margin = m.predict(X_va, raw_score=True)
        return expit(raw_margin), m

    params = {**base_params, "objective": "binary"}
    if imbalance_mode == "sqrt_weight":
        spw = float(np.sqrt((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)))
        params["scale_pos_weight"] = spw
    elif imbalance_mode == "full_weight":
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        params["scale_pos_weight"] = spw

    m = lgb.LGBMClassifier(**params)
    sw_tr = sample_weight_tr[tr_mask] if sample_weight_tr is not None else None
    m.fit(
        X_tr.iloc[tr_mask], y_tr[tr_mask],
        sample_weight=sw_tr,
        eval_set=[(X_tr.iloc[es_mask], y_tr[es_mask])],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    return m.predict_proba(X_va)[:, 1], m


def run_xgb_fit_predict(
    df_tr: pd.DataFrame, y_tr: np.ndarray, df_va: pd.DataFrame, cols: list, cat_cols: list,
    scale_pos_weight: float = 1.0,
) -> np.ndarray:
    X_tr = prepare_lgb_df(df_tr, cols, cat_cols)
    X_va = prepare_lgb_df(df_va, cols, cat_cols)
    rng = np.random.default_rng(SEED)
    pos_i = np.where(y_tr == 1)[0]
    neg_i = np.where(y_tr == 0)[0]
    es_mask = np.zeros(len(y_tr), dtype=bool)
    es_mask[rng.choice(pos_i, size=max(int(0.15 * len(pos_i)), 10), replace=False)] = True
    es_mask[rng.choice(neg_i, size=int(0.15 * len(neg_i)), replace=False)] = True
    tr_mask = ~es_mask

    m = xgb.XGBClassifier(
        tree_method="hist",
        n_jobs=min(os.cpu_count() or 8, 24),
        enable_categorical=True,
        max_cat_to_onehot=4,
        max_cat_threshold=16,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=5.0,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=10.0,
        scale_pos_weight=scale_pos_weight,
        n_estimators=700,
        eval_metric="auc",
        early_stopping_rounds=60,
        random_state=SEED,
    )
    m.fit(
        X_tr.iloc[tr_mask], y_tr[tr_mask],
        eval_set=[(X_tr.iloc[es_mask], y_tr[es_mask])],
        verbose=False,
    )
    return m.predict_proba(X_va)[:, 1]


def run_catboost_fit_predict(df_tr: pd.DataFrame, y_tr: np.ndarray, df_va: pd.DataFrame, cols: list, cat_cols: list) -> np.ndarray:
    X_tr = df_tr[cols].copy()
    X_va = df_va[cols].copy()
    present_cats = [c for c in cat_cols if c in cols]
    for c in present_cats:
        X_tr[c] = X_tr[c].astype(str)
        X_va[c] = X_va[c].astype(str)

    rng = np.random.default_rng(SEED)
    pos_i = np.where(y_tr == 1)[0]
    neg_i = np.where(y_tr == 0)[0]
    es_mask = np.zeros(len(y_tr), dtype=bool)
    es_mask[rng.choice(pos_i, size=max(int(0.15 * len(pos_i)), 10), replace=False)] = True
    es_mask[rng.choice(neg_i, size=int(0.15 * len(neg_i)), replace=False)] = True
    tr_mask = ~es_mask

    m = CatBoostClassifier(
        iterations=600,
        learning_rate=0.04,
        depth=5,
        l2_leaf_reg=15.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=SEED,
        thread_count=min(os.cpu_count() or 8, 24),
        early_stopping_rounds=50,
        verbose=False,
    )
    tr_pool = Pool(X_tr.iloc[tr_mask], y_tr[tr_mask], cat_features=present_cats)
    es_pool = Pool(X_tr.iloc[es_mask], y_tr[es_mask], cat_features=present_cats)
    va_pool = Pool(X_va, cat_features=present_cats)
    m.fit(tr_pool, eval_set=es_pool, use_best_model=True)
    return m.predict_proba(va_pool)[:, 1]


def run_pu_elkan_noto_lgb(df_tr: pd.DataFrame, y_tr: np.ndarray, df_va: pd.DataFrame, cols: list, cat_cols: list) -> np.ndarray:
    """
    Domain Baseline (Camp 4): Two-stage Elkan & Noto (KDD 2008) Positive-Unlabeled Learning with LightGBM.
    Stage 1 estimates s(x) = P(labeled=1 | x) and c = E[s(x) | y=1] on holdout positives,
    then reweights unlabeled samples by their posterior P(y=1|x) vs P(y=0|x) to train Stage 2.
    """
    X_tr = prepare_lgb_df(df_tr, cols, cat_cols)
    X_va = prepare_lgb_df(df_va, cols, cat_cols)
    rng = np.random.default_rng(SEED + 19)
    pos_i = np.where(y_tr == 1)[0]
    neg_i = np.where(y_tr == 0)[0]
    cal_mask = np.zeros(len(y_tr), dtype=bool)
    cal_mask[rng.choice(pos_i, size=max(int(0.25 * len(pos_i)), 20), replace=False)] = True
    cal_mask[rng.choice(neg_i, size=int(0.20 * len(neg_i)), replace=False)] = True
    fit_mask = ~cal_mask

    m1 = lgb.LGBMClassifier(
        learning_rate=0.04, num_leaves=31, max_depth=6, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=10.0,
        n_estimators=350, n_jobs=min(os.cpu_count() or 8, 24), random_state=SEED, verbose=-1,
    )
    m1.fit(X_tr.iloc[fit_mask], y_tr[fit_mask])
    p_cal = m1.predict_proba(X_tr.iloc[cal_mask])[:, 1]
    c_est = float(np.clip(np.mean(p_cal[y_tr[cal_mask] == 1]), 0.02, 0.99))

    # Compute Elkan-Noto unlabeled sample weights w(x) = ((1-c)/c) * (s(x)/(1-s(x)))
    s_u = np.clip(m1.predict_proba(X_tr)[:, 1], 1e-6, 1.0 - 1e-6)
    p_pos_u = np.clip(s_u / c_est, 0.0, 0.85)
    # Soft reliable-negative weighting: downweight high-probability hidden positives in U
    sw = np.ones(len(y_tr), dtype=np.float64)
    u_mask = (y_tr == 0)
    sw[u_mask] = np.clip(1.0 - p_pos_u[u_mask], 0.15, 1.0)

    preds, _ = run_lgb_fit_predict(df_tr, y_tr, df_va, np.zeros(len(df_va)), cols, cat_cols, imbalance_mode="none", sample_weight_tr=sw)
    return np.clip(preds / c_est, 0.0, 1.0)


def fit_predict_lr_rf_iforest(df_tr: pd.DataFrame, y_tr: np.ndarray, df_va: pd.DataFrame, num_cols: list, cat_cols: list):
    """Run Camp 1 (IsolationForest) and Camp 2 (LogisticRegression, RandomForest) with OOF target encoding."""
    # Out-of-fold frequency + target encoding for categorical cols (fit strictly on df_tr!)
    Xtr = df_tr[num_cols].copy()
    Xva = df_va[num_cols].copy()
    g_rate = float(y_tr.mean())
    for c in cat_cols:
        s_tr = df_tr[c].astype(str)
        s_va = df_va[c].astype(str)
        stats = pd.DataFrame({"c": s_tr, "y": y_tr}).groupby("c")["y"].agg(["count", "sum"])
        te = (stats["sum"] + 50.0 * g_rate) / (stats["count"] + 50.0)
        freq = np.log1p(stats["count"])
        Xtr[f"{c}_te"] = s_tr.map(te).fillna(g_rate).to_numpy(dtype=np.float32)
        Xva[f"{c}_te"] = s_va.map(te).fillna(g_rate).to_numpy(dtype=np.float32)
        Xtr[f"{c}_freq"] = s_tr.map(freq).fillna(0.0).to_numpy(dtype=np.float32)
        Xva[f"{c}_freq"] = s_va.map(freq).fillna(0.0).to_numpy(dtype=np.float32)

    Xtr_np = np.nan_to_num(Xtr.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Xva_np = np.nan_to_num(Xva.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler()
    Xtr_sc = np.clip(scaler.fit_transform(Xtr_np), -10.0, 10.0)
    Xva_sc = np.clip(scaler.transform(Xva_np), -10.0, 10.0)

    # 1. Isolation Forest (unsupervised anomaly score, higher = more anomalous)
    rng = np.random.default_rng(SEED)
    if_idx = rng.choice(len(Xtr_sc), size=min(len(Xtr_sc), 200_000), replace=False)
    iso = IsolationForest(n_estimators=150, max_samples=2048, contamination="auto", n_jobs=min(os.cpu_count() or 8, 24), random_state=SEED)
    iso.fit(Xtr_sc[if_idx])
    raw_anom = -iso.score_samples(Xva_sc)
    p_iso = (raw_anom - raw_anom.min()) / max(raw_anom.max() - raw_anom.min(), 1e-9)

    # 2. Logistic Regression (L2, class-balanced)
    lr = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced", solver="lbfgs", random_state=SEED)
    lr.fit(Xtr_sc, y_tr)
    p_lr = lr.predict_proba(Xva_sc)[:, 1]

    # 3. Random Forest (balanced subsample, 200 trees, depth 14 to prevent 2.3M overfit & memory blowup)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=14, min_samples_leaf=30,
        class_weight="balanced_subsample", max_samples=250_000,
        n_jobs=min(os.cpu_count() or 8, 24), random_state=SEED,
    )
    rf.fit(Xtr_np, y_tr)
    p_rf = rf.predict_proba(Xva_np)[:, 1]

    return p_iso, p_lr, p_rf


def evaluate_all_models_cv(df: pd.DataFrame, schema: dict) -> tuple:
    print("\n================ TRACK A: 5-FOLD STRATIFIED GROUP CV (by NPI) ================", flush=True)
    cat_cols = schema["cat_cols"]
    raw_cols = schema["raw_base_cols"]
    raw_num_cols = [c for c in raw_cols if c not in cat_cols]
    naive_cols = schema["naive_cols"]
    micro_oof = schema["micro_oof_cols"]
    micro_ins = schema["micro_ins_cols"]
    macro_cv = schema["macro_cv_cols"]
    macro_ins = schema["macro_ins_cols"]
    tfidf_cols = schema["tfidf_cols"]

    hcf_cols = raw_cols + micro_oof + macro_cv

    y_all = df["y_full"].to_numpy(dtype=np.int32)
    pay_all = df["Tot_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64)
    folds = df["cv_fold"].to_numpy()
    n = len(df)

    model_names = [
        "IsolationForest", "LogisticRegression", "RandomForest", "TabularResNet",
        "XGBoost", "LightGBM", "CatBoost",
        "HCPCS_TFIDF_LGB", "PU_LGB",
        "HCF_XGBoost", "HCF_LightGBM", "HCF_CatBoost",
        # RQ3 Core Ablation (fixed strongest XGBoost backbone + LightGBM backup)
        "Abl_NaivePeer_XGB", "Abl_MacroOnly_XGB", "Abl_MicroOnly_XGB", "Abl_InSampleCF_XGB",
        "Abl_NaivePeer_LGB", "Abl_MacroOnly_LGB", "Abl_MicroOnly_LGB", "Abl_InSampleCF_LGB",
        # RQ3 Imbalance strategies on HCF_LightGBM
        "Imb_SqrtWeight", "Imb_FullWeight", "Imb_RUS_Bag", "Imb_FocalLoss",
    ]
    oof_preds = {m: np.zeros(n, dtype=np.float32) for m in model_names}

    for f in range(5):
        t_f = time.perf_counter()
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        df_tr, df_va = df.iloc[tr_idx], df.iloc[va_idx]
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        print(f"--- Fold {f+1}/5: train={len(tr_idx):,} (pos={y_tr.sum()}), val={len(va_idx):,} (pos={y_va.sum()}) ---", flush=True)

        # Camp 1 & 2 (IForest, LR, RF, TabularResNet)
        p_iso, p_lr, p_rf = fit_predict_lr_rf_iforest(df_tr, y_tr, df_va, raw_num_cols, cat_cols)
        oof_preds["IsolationForest"][va_idx] = p_iso
        oof_preds["LogisticRegression"][va_idx] = p_lr
        oof_preds["RandomForest"][va_idx] = p_rf
        oof_preds["TabularResNet"][va_idx] = fit_predict_tabular_resnet(df_tr, y_tr, df_va, raw_num_cols, cat_cols)

        # Camp 3: Vanilla SOTA GBDTs (Raw features)
        oof_preds["XGBoost"][va_idx] = run_xgb_fit_predict(df_tr, y_tr, df_va, raw_cols, cat_cols)
        oof_preds["LightGBM"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, raw_cols, cat_cols)
        oof_preds["CatBoost"][va_idx] = run_catboost_fit_predict(df_tr, y_tr, df_va, raw_cols, cat_cols)

        # Camp 4: Domain Peer Baselines
        oof_preds["HCPCS_TFIDF_LGB"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, raw_cols + tfidf_cols, cat_cols)
        oof_preds["PU_LGB"][va_idx] = run_pu_elkan_noto_lgb(df_tr, y_tr, df_va, raw_cols, cat_cols)

        # Camp 5: Ours (HCF across all 3 GBDT backbones)
        oof_preds["HCF_XGBoost"][va_idx] = run_xgb_fit_predict(df_tr, y_tr, df_va, hcf_cols, cat_cols)
        oof_preds["HCF_LightGBM"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, hcf_cols, cat_cols)
        oof_preds["HCF_CatBoost"][va_idx] = run_catboost_fit_predict(df_tr, y_tr, df_va, hcf_cols, cat_cols)

        # RQ3 Core Ablation (fixed XGBoost & LightGBM backbones)
        oof_preds["Abl_NaivePeer_XGB"][va_idx] = run_xgb_fit_predict(df_tr, y_tr, df_va, raw_cols + naive_cols, cat_cols)
        oof_preds["Abl_MacroOnly_XGB"][va_idx] = run_xgb_fit_predict(df_tr, y_tr, df_va, raw_cols + macro_cv, cat_cols)
        oof_preds["Abl_MicroOnly_XGB"][va_idx] = run_xgb_fit_predict(df_tr, y_tr, df_va, raw_cols + micro_oof, cat_cols)
        oof_preds["Abl_InSampleCF_XGB"][va_idx] = run_xgb_fit_predict(df_tr, y_tr, df_va, raw_cols + micro_ins + macro_ins, cat_cols)

        oof_preds["Abl_NaivePeer_LGB"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, raw_cols + naive_cols, cat_cols)
        oof_preds["Abl_MacroOnly_LGB"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, raw_cols + macro_cv, cat_cols)
        oof_preds["Abl_MicroOnly_LGB"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, raw_cols + micro_oof, cat_cols)
        oof_preds["Abl_InSampleCF_LGB"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, raw_cols + micro_ins + macro_ins, cat_cols)

        # RQ3 Imbalance Orthogonal Comparison (fixed HCF_LightGBM)
        oof_preds["Imb_SqrtWeight"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, hcf_cols, cat_cols, imbalance_mode="sqrt_weight")
        oof_preds["Imb_FullWeight"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, hcf_cols, cat_cols, imbalance_mode="full_weight")
        oof_preds["Imb_RUS_Bag"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, hcf_cols, cat_cols, imbalance_mode="rus_bag")
        oof_preds["Imb_FocalLoss"][va_idx], _ = run_lgb_fit_predict(df_tr, y_tr, df_va, y_va, hcf_cols, cat_cols, imbalance_mode="focal")

        print(
            f"  Fold {f+1} done in {time.perf_counter()-t_f:.1f}s | "
            f"LGB PR-AUC={average_precision_score(y_va, oof_preds['LightGBM'][va_idx]):.4f} -> "
            f"HCF-LGB={average_precision_score(y_va, oof_preds['HCF_LightGBM'][va_idx]):.4f} | "
            f"XGB={average_precision_score(y_va, oof_preds['XGBoost'][va_idx]):.4f} -> "
            f"HCF-XGB={average_precision_score(y_va, oof_preds['HCF_XGBoost'][va_idx]):.4f}",
            flush=True,
        )

    metrics = {}
    for m in model_names:
        metrics[m] = compute_metrics(y_all, oof_preds[m], pay_all)
        print(
            f"[CV] {m:20s} | PR-AUC={metrics[m]['pr_auc']:.4f} [{metrics[m]['pr_auc_ci_low']:.4f},{metrics[m]['pr_auc_ci_high']:.4f}] | "
            f"ROC={metrics[m]['roc_auc']:.4f} | R@1%={metrics[m]['recall_top_1p0pct']:.4f} | $Cap@1%={metrics[m]['dollar_capture_top_1p0pct']:.4f}",
            flush=True,
        )

    sig_tests = {
        "HCF_LGB_vs_LGB": paired_bootstrap_pvalue(y_all, oof_preds["HCF_LightGBM"], oof_preds["LightGBM"]),
        "HCF_XGB_vs_XGB": paired_bootstrap_pvalue(y_all, oof_preds["HCF_XGBoost"], oof_preds["XGBoost"]),
        "HCF_Cat_vs_Cat": paired_bootstrap_pvalue(y_all, oof_preds["HCF_CatBoost"], oof_preds["CatBoost"]),
        "HCF_XGB_vs_TFIDF": paired_bootstrap_pvalue(y_all, oof_preds["HCF_XGBoost"], oof_preds["HCPCS_TFIDF_LGB"]),
        "HCF_XGB_vs_PU": paired_bootstrap_pvalue(y_all, oof_preds["HCF_XGBoost"], oof_preds["PU_LGB"]),
        "HCF_XGB_vs_InSample": paired_bootstrap_pvalue(y_all, oof_preds["HCF_XGBoost"], oof_preds["Abl_InSampleCF_XGB"]),
        "HCF_LGB_vs_InSample": paired_bootstrap_pvalue(y_all, oof_preds["HCF_LightGBM"], oof_preds["Abl_InSampleCF_LGB"]),
    }

    pred_df = pd.DataFrame({
        "Rndrng_NPI": df["Rndrng_NPI"].values,
        "Year": df["Year"].values,
        "cv_fold": folds,
        "y_full": y_all,
        "Tot_Mdcr_Pymt_Amt": pay_all,
        "Rndrng_Prvdr_Type": df["Rndrng_Prvdr_Type"].values,
        "Rndrng_Prvdr_State_Abrvtn": df["Rndrng_Prvdr_State_Abrvtn"].values,
    })
    for m in model_names:
        pred_df[f"prob_{m}"] = oof_preds[m]
    pred_df.to_parquet(os.path.join(RESULTS_DIR, "predictions_cv.parquet"), index=False)

    return metrics, sig_tests


def evaluate_all_models_oot(df: pd.DataFrame, schema: dict) -> tuple:
    print("\n================ TRACK B: STRICT PROSPECTIVE OOT (2022 -> 2023) ================", flush=True)
    cat_cols = schema["cat_cols"]
    raw_cols = schema["raw_base_cols"]
    raw_num_cols = [c for c in raw_cols if c not in cat_cols]
    micro_oof = schema["micro_oof_cols"]
    macro_oot = schema["macro_oot_cols"]
    tfidf_cols = schema["tfidf_cols"]
    hcf_oot_cols = raw_cols + micro_oof + macro_oot

    # Train: 2022 providers labeled strictly by exclusions known up to 2024-12-31 (173 historical positives)
    tr_df = df[df["Year"] == 2022].reset_index(drop=True)
    # Test: 2023 providers NOT yet caught by end of 2024 -> predict brand-new future 2025-2026 exclusions (235 unseen positives)!
    te_df = df[(df["Year"] == 2023) & (df["caught_by_2024"] == 0)].reset_index(drop=True)

    y_tr = tr_df["y_oot_train"].to_numpy(dtype=np.int32)
    y_te = te_df["y_oot_test"].to_numpy(dtype=np.int32)
    pay_te = te_df["Tot_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64)
    print(f"OOT Train (2022): {len(tr_df):,} (pos={y_tr.sum()}) | OOT Test (2023 unseen future): {len(te_df):,} (pos={y_te.sum()})", flush=True)

    oot_preds = {}
    p_iso, p_lr, p_rf = fit_predict_lr_rf_iforest(tr_df, y_tr, te_df, raw_num_cols, cat_cols)
    oot_preds["IsolationForest"] = p_iso
    oot_preds["LogisticRegression"] = p_lr
    oot_preds["RandomForest"] = p_rf
    oot_preds["TabularResNet"] = fit_predict_tabular_resnet(tr_df, y_tr, te_df, raw_num_cols, cat_cols)

    oot_preds["XGBoost"] = run_xgb_fit_predict(tr_df, y_tr, te_df, raw_cols, cat_cols)
    oot_preds["LightGBM"], _ = run_lgb_fit_predict(tr_df, y_tr, te_df, y_te, raw_cols, cat_cols)
    oot_preds["CatBoost"] = run_catboost_fit_predict(tr_df, y_tr, te_df, raw_cols, cat_cols)

    oot_preds["HCPCS_TFIDF_LGB"], _ = run_lgb_fit_predict(tr_df, y_tr, te_df, y_te, raw_cols + tfidf_cols, cat_cols)
    oot_preds["PU_LGB"] = run_pu_elkan_noto_lgb(tr_df, y_tr, te_df, raw_cols, cat_cols)

    oot_preds["HCF_XGBoost"] = run_xgb_fit_predict(tr_df, y_tr, te_df, hcf_oot_cols, cat_cols)
    oot_preds["HCF_LightGBM"], _ = run_lgb_fit_predict(tr_df, y_tr, te_df, y_te, hcf_oot_cols, cat_cols)
    oot_preds["HCF_CatBoost"] = run_catboost_fit_predict(tr_df, y_tr, te_df, hcf_oot_cols, cat_cols)

    # Also save OOT ablation
    oot_preds["Abl_MacroOnly_LGB"], _ = run_lgb_fit_predict(tr_df, y_tr, te_df, y_te, raw_cols + macro_oot, cat_cols)
    oot_preds["Abl_MicroOnly_LGB"], _ = run_lgb_fit_predict(tr_df, y_tr, te_df, y_te, raw_cols + micro_oof, cat_cols)

    metrics = {}
    for m, probs in oot_preds.items():
        metrics[m] = compute_metrics(y_te, probs, pay_te)
        print(
            f"[OOT] {m:20s} | PR-AUC={metrics[m]['pr_auc']:.4f} [{metrics[m]['pr_auc_ci_low']:.4f},{metrics[m]['pr_auc_ci_high']:.4f}] | "
            f"ROC={metrics[m]['roc_auc']:.4f} | R@1%={metrics[m]['recall_top_1p0pct']:.4f} | $Cap@1%={metrics[m]['dollar_capture_top_1p0pct']:.4f}",
            flush=True,
        )

    sig_tests = {
        "HCF_LGB_vs_LGB": paired_bootstrap_pvalue(y_te, oot_preds["HCF_LightGBM"], oot_preds["LightGBM"]),
        "HCF_XGB_vs_XGB": paired_bootstrap_pvalue(y_te, oot_preds["HCF_XGBoost"], oot_preds["XGBoost"]),
        "HCF_Cat_vs_Cat": paired_bootstrap_pvalue(y_te, oot_preds["HCF_CatBoost"], oot_preds["CatBoost"]),
    }

    pred_df = pd.DataFrame({
        "Rndrng_NPI": te_df["Rndrng_NPI"].values,
        "Year": te_df["Year"].values,
        "y_oot_test": y_te,
        "Tot_Mdcr_Pymt_Amt": pay_te,
        "Rndrng_Prvdr_Type": te_df["Rndrng_Prvdr_Type"].values,
        "Rndrng_Prvdr_State_Abrvtn": te_df["Rndrng_Prvdr_State_Abrvtn"].values,
    })
    for m, probs in oot_preds.items():
        pred_df[f"prob_{m}"] = probs.astype(np.float32)
    pred_df.to_parquet(os.path.join(RESULTS_DIR, "predictions_oot.parquet"), index=False)

    return metrics, sig_tests


def run_sensitivity_study(df: pd.DataFrame, schema: dict) -> dict:
    print("\n================ RQ3 SENSITIVITY: LAMBDA & K-FOLDS ================", flush=True)
    svc_comb = os.path.join(DATA_DIR, "CMS_PartB_Svc_2022_2023.parquet")
    cat_cols = schema["cat_cols"]
    raw_cols = schema["raw_base_cols"]
    macro_cv = schema["macro_cv_cols"]
    z_cols = schema["z_cols"]
    y_all = df["y_full"].to_numpy(dtype=np.int32)
    pay_all = df["Tot_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64)
    folds5 = df["cv_fold"].to_numpy()

    sens = {"lambda_sweep": [], "k_folds_sweep": []}

    # (A) Empirical Bayes smoothing lambda sweep in {5, 10, 20, 50, 100}
    fold_map5 = df[["Rndrng_NPI", "Year", "cv_fold"]].copy()
    for lam in [5.0, 10.0, 20.0, 50.0, 100.0]:
        micro_tmp = feat_mod.compute_micro_residuals_duckdb(svc_comb, fold_map5, k_folds=5, lam=lam, in_sample=False)
        m_cols = [c for c in micro_tmp.columns if c.startswith("micro_") and c != "micro_exp_tot_pay"]
        tmp_df = df[["Rndrng_NPI", "Year"] + raw_cols + macro_cv].merge(
            micro_tmp[["Rndrng_NPI", "Year"] + m_cols], on=["Rndrng_NPI", "Year"], how="left"
        )
        tmp_df[m_cols] = tmp_df[m_cols].fillna(0.0).astype(np.float32)
        oof = np.zeros(len(df), dtype=np.float32)
        use_cols = raw_cols + m_cols + macro_cv
        for f in range(5):
            tr_i, va_i = np.where(folds5 != f)[0], np.where(folds5 == f)[0]
            oof[va_i] = run_xgb_fit_predict(tmp_df.iloc[tr_i], y_all[tr_i], tmp_df.iloc[va_i], use_cols, cat_cols)
        met = compute_metrics(y_all, oof, pay_all, n_boot=200)
        met["lambda"] = lam
        sens["lambda_sweep"].append(met)
        print(f"  [SENS lambda={lam:5.1f}] PR-AUC={met['pr_auc']:.5f} | ROC={met['roc_auc']:.5f} | R@1%={met['recall_top_1p0pct']:.4f}", flush=True)

    # (B) Cross-Fitting K-folds sweep in {3, 5, 10} (recomputing both Micro and Macro cross-fitting!)
    y_targets = {
        "pay": df["log_tot_pay"].to_numpy(),
        "chrg": df["log_tot_chrg"].to_numpy(),
        "alowd": df["log_tot_alowd"].to_numpy(),
        "srvcs": df["log_tot_srvcs"].to_numpy(),
        "ppb": df["log_pay_per_bene"].to_numpy(),
        "spb": df["log_srvcs_per_bene"].to_numpy(),
    }
    for k_val in [3, 5, 10]:
        fcol = "cv_fold" if k_val == 5 else f"cv_fold_k{k_val}"
        if k_val == 5:
            m_cols = schema["micro_oof_cols"]
            mac_cols = schema["macro_cv_cols"]
            tmp_df = df[["Rndrng_NPI", "Year"] + raw_cols + m_cols + mac_cols]
        else:
            f_map = df[["Rndrng_NPI", "Year", fcol]].rename(columns={fcol: "cv_fold"})
            micro_k = feat_mod.compute_micro_residuals_duckdb(svc_comb, f_map, k_folds=k_val, lam=20.0, in_sample=False)
            m_cols = [c for c in micro_k.columns if c.startswith("micro_") and c != "micro_exp_tot_pay"]
            macro_k = feat_mod.compute_macro_cf_residuals(
                df, z_cols, cat_cols, y_targets, fold_col=fcol, y_label_col="y_full", oot_mode=False, in_sample=False, prefix=f"mk{k_val}"
            )
            mac_cols = [c for c in macro_k.columns if ("_res_" in c or "_zres_" in c or "excess_pay" in c)]
            tmp_df = pd.concat([df[["Rndrng_NPI", "Year"] + raw_cols].reset_index(drop=True), macro_k[mac_cols].reset_index(drop=True)], axis=1)
            tmp_df = tmp_df.merge(micro_k[["Rndrng_NPI", "Year"] + m_cols], on=["Rndrng_NPI", "Year"], how="left")
            tmp_df[m_cols] = tmp_df[m_cols].fillna(0.0).astype(np.float32)

        # Evaluate strictly on the matching K-fold NPI-grouped split (zero cross-fold leakage!)
        folds_k = df[fcol].to_numpy()
        oof = np.zeros(len(df), dtype=np.float32)
        use_cols = raw_cols + m_cols + mac_cols
        for f in range(k_val):
            tr_i, va_i = np.where(folds_k != f)[0], np.where(folds_k == f)[0]
            oof[va_i] = run_xgb_fit_predict(tmp_df.iloc[tr_i], y_all[tr_i], tmp_df.iloc[va_i], use_cols, cat_cols)
        met = compute_metrics(y_all, oof, pay_all, n_boot=200)
        met["K_folds"] = k_val
        sens["k_folds_sweep"].append(met)
        print(f"  [SENS K={k_val:2d}] PR-AUC={met['pr_auc']:.5f} | ROC={met['roc_auc']:.5f} | R@1%={met['recall_top_1p0pct']:.4f}", flush=True)

    return sens


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(os.path.join(DATA_DIR, "features_master.parquet"))
    with open(os.path.join(RESULTS_DIR, "feature_schema.json")) as f:
        schema = json.load(f)

    cv_metrics, cv_sig = evaluate_all_models_cv(df, schema)
    oot_metrics, oot_sig = evaluate_all_models_oot(df, schema)
    sens = run_sensitivity_study(df, schema)

    all_res = {
        "track_a_cv": cv_metrics,
        "track_a_significance": cv_sig,
        "track_b_oot": oot_metrics,
        "track_b_significance": oot_sig,
        "rq3_sensitivity": sens,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = os.path.join(RESULTS_DIR, "rq2_rq3_results.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n[ALL DONE] Saved {out_path} in {all_res['total_runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
