"""
Step 3: Leakage-Free Dataset & Dual-Layer Hierarchical Cross-Fitted Counterfactual Residual Builder.
Produces:
  - data/features_master.parquet : ~2.3M provider-year rows (2022 & 2023) with:
      * Deterministic 5-fold NPI-grouped CV fold assignment (cv_fold)
      * Leakage-free labels for Track A (y_full: EXCLDATE >= Year0101)
      * Strict prospective OOT labels for Track B (y_oot_train for 2022: 2022<=EXCL<=2023;
        y_oot_test for 2023: EXCL>=2024, excluding NPIs already caught by end of 2023)
      * Raw provider + clinical case-mix features (Baseline)
      * Naive (State, Specialty) mean/robust-Z residuals (Ablation B1)
      * Micro Claim-Line Out-of-Fold Empirical Bayes Counterfactual Residuals (for K=5, lambda=20,
        plus In-Sample non-OOF version for Ablation B3)
      * Macro Provider-Level Cross-Fitted Counterfactual Residuals (DML-style Z -> Y)
      * Payment-weighted HCPCS TF-IDF + TruncatedSVD features (Domain Baseline)
  - Also supports generating sensitivity variants (K in {3, 5, 10}, lambda in {5, 10, 20, 50, 100}).
"""
import os
import json
import time
import numpy as np
import pandas as pd
import duckdb
import lightgbm as lgb
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HCF_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RESULTS_DIR = os.environ.get("HCF_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
SEED = 42

FRAUD_CODES_SQL = (
    "('1128a1','1128a2','1128a3','1128a4','1128b1','1128b2','1128b3',"
    "'1128b4','1128b5','1128b6','1128b7','1128b8','1128b16')"
)


def compute_micro_residuals_duckdb(
    svc_path: str,
    fold_map_df: pd.DataFrame,
    k_folds: int = 5,
    lam: float = 20.0,
    in_sample: bool = False,
) -> pd.DataFrame:
    """
    Compute Claim-Line Hierarchical Empirical Bayes Counterfactual Residuals on ~19M rows.
    If in_sample=False: strictly excludes fold_id of provider i (out-of-fold cross-fitting).
    If in_sample=True: includes provider i itself (in-sample ablation baseline).
    """
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={min(os.cpu_count() or 8, 32)};")
    con.register("fold_map", fold_map_df)

    sub_expr = "0" if in_sample else "1"

    sql = f"""
    WITH raw AS (
        SELECT
            s.Rndrng_NPI,
            s.Year,
            COALESCE(s.Rndrng_Prvdr_State_Abrvtn, 'UNK') AS State,
            COALESCE(s.Rndrng_Prvdr_Type, 'UNK') AS Specialty,
            COALESCE(s.HCPCS_Cd, 'UNK') AS HCPCS_Cd,
            SUBSTR(COALESCE(s.HCPCS_Cd, 'UNK'), 1, 4) AS hcpcs_fam,
            COALESCE(s.Place_Of_Srvc, 'O') AS Place_Of_Srvc,
            COALESCE(s.HCPCS_Drug_Ind, 'N') AS HCPCS_Drug_Ind,
            fm.cv_fold AS fold_id,
            GREATEST(COALESCE(s.Tot_Benes, 1.0), 1.0) AS Tot_Benes,
            GREATEST(COALESCE(s.Tot_Srvcs, 1.0), 1.0) AS Tot_Srvcs,
            GREATEST(COALESCE(s.Tot_Bene_Day_Srvcs, 1.0), 1.0) AS Tot_Bene_Day_Srvcs,
            GREATEST(COALESCE(s.Avg_Sbmtd_Chrg, 0.0), 0.0) AS Avg_Sbmtd_Chrg,
            GREATEST(COALESCE(s.Avg_Mdcr_Alowd_Amt, 0.0), 0.0) AS Avg_Mdcr_Alowd_Amt,
            GREATEST(COALESCE(s.Avg_Mdcr_Pymt_Amt, 0.0), 0.0) AS Avg_Mdcr_Pymt_Amt,
            LN(1.0 + GREATEST(COALESCE(s.Avg_Sbmtd_Chrg, 0.0), 0.0)) AS log_chrg,
            LN(1.0 + GREATEST(COALESCE(s.Avg_Mdcr_Pymt_Amt, 0.0), 0.0)) AS log_pay,
            LN((1.0 + GREATEST(COALESCE(s.Avg_Sbmtd_Chrg, 0.0), 0.0)) / (1.0 + GREATEST(COALESCE(s.Avg_Mdcr_Alowd_Amt, 0.0), 0.0))) AS log_markup,
            LN(1.0 + GREATEST(COALESCE(s.Tot_Srvcs, 1.0), 1.0) / GREATEST(COALESCE(s.Tot_Benes, 1.0), 1.0)) AS log_spb,
            LN(1.0 + GREATEST(COALESCE(s.Tot_Srvcs, 1.0), 1.0)) AS log_vol,
            LN(1.0 + (GREATEST(COALESCE(s.Tot_Srvcs, 1.0), 1.0) * GREATEST(COALESCE(s.Avg_Mdcr_Pymt_Amt, 0.0), 0.0)) / GREATEST(COALESCE(s.Tot_Benes, 1.0), 1.0)) AS log_ppb,
            GREATEST(COALESCE(s.Tot_Srvcs, 1.0), 1.0) * GREATEST(COALESCE(s.Avg_Mdcr_Pymt_Amt, 0.0), 0.0) AS line_pay,
            GREATEST(COALESCE(s.Tot_Srvcs, 1.0), 1.0) * GREATEST(COALESCE(s.Avg_Sbmtd_Chrg, 0.0), 0.0) AS line_chrg
        FROM read_parquet('{svc_path}') s
        INNER JOIN fold_map fm ON s.Rndrng_NPI = fm.Rndrng_NPI AND s.Year = fm.Year
    ),
    -- National (Year, HCPCS, Place) sums
    nat_tot AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc,
               COUNT(*) AS n_nat,
               SUM(log_chrg) AS s_chrg_nat, SUM(log_pay) AS s_pay_nat,
               SUM(log_markup) AS s_mk_nat, SUM(log_spb) AS s_spb_nat,
               SUM(log_vol) AS s_vol_nat, SUM(log_ppb) AS s_ppb_nat
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc
    ),
    nat_fold AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc, fold_id,
               COUNT(*) AS nf_nat,
               SUM(log_chrg) AS sf_chrg_nat, SUM(log_pay) AS sf_pay_nat,
               SUM(log_markup) AS sf_mk_nat, SUM(log_spb) AS sf_spb_nat,
               SUM(log_vol) AS sf_vol_nat, SUM(log_ppb) AS sf_ppb_nat
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc, fold_id
    ),
    -- State-level (Year, HCPCS, Place, State) sums
    st_tot AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc, State,
               COUNT(*) AS n_st,
               SUM(log_chrg) AS s_chrg_st, SUM(log_pay) AS s_pay_st,
               SUM(log_markup) AS s_mk_st, SUM(log_spb) AS s_spb_st,
               SUM(log_vol) AS s_vol_st, SUM(log_ppb) AS s_ppb_st
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc, State
    ),
    st_fold AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc, State, fold_id,
               COUNT(*) AS nf_st,
               SUM(log_chrg) AS sf_chrg_st, SUM(log_pay) AS sf_pay_st,
               SUM(log_markup) AS sf_mk_st, SUM(log_spb) AS sf_spb_st,
               SUM(log_vol) AS sf_vol_st, SUM(log_ppb) AS sf_ppb_st
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc, State, fold_id
    ),
    -- Specialty x 4-char HCPCS family baseline (captures upcoding within CPT families like 9921x/9922x)
    fam_tot AS (
        SELECT Year, Specialty, hcpcs_fam, Place_Of_Srvc,
               COUNT(*) AS n_fam, SUM(log_pay) AS s_pay_fam
        FROM raw GROUP BY Year, Specialty, hcpcs_fam, Place_Of_Srvc
    ),
    fam_fold AS (
        SELECT Year, Specialty, hcpcs_fam, Place_Of_Srvc, fold_id,
               COUNT(*) AS nf_fam, SUM(log_pay) AS sf_pay_fam
        FROM raw GROUP BY Year, Specialty, hcpcs_fam, Place_Of_Srvc, fold_id
    ),
    -- Global fallback per year
    yr_glob AS (
        SELECT Year, AVG(log_chrg) AS g_chrg, AVG(log_pay) AS g_pay, AVG(log_markup) AS g_mk,
               AVG(log_spb) AS g_spb, AVG(log_vol) AS g_vol, AVG(log_ppb) AS g_ppb
        FROM raw GROUP BY Year
    ),
    scored AS (
        SELECT
            r.Rndrng_NPI,
            r.Year,
            r.line_pay,
            r.line_chrg,
            r.Tot_Benes,
            r.Tot_Srvcs,
            r.Tot_Bene_Day_Srvcs,
            CASE WHEN r.Place_Of_Srvc = 'F' THEN 1.0 ELSE 0.0 END AS is_fac,
            CASE WHEN r.HCPCS_Drug_Ind = 'Y' THEN 1.0 ELSE 0.0 END AS is_drug,
            -- Empirical Bayes shrunken out-of-fold expected values
            r.log_chrg - (
                ((st.s_chrg_st - {sub_expr}*sf.sf_chrg_st) + {lam} * (
                    CASE WHEN (nt.n_nat - {sub_expr}*nf.nf_nat) > 0
                         THEN (nt.s_chrg_nat - {sub_expr}*nf.sf_chrg_nat) / (nt.n_nat - {sub_expr}*nf.nf_nat)
                         ELSE yg.g_chrg END
                )) / ((st.n_st - {sub_expr}*sf.nf_st) + {lam})
            ) AS r_chrg,
            r.log_pay - (
                ((st.s_pay_st - {sub_expr}*sf.sf_pay_st) + {lam} * (
                    CASE WHEN (nt.n_nat - {sub_expr}*nf.nf_nat) > 0
                         THEN (nt.s_pay_nat - {sub_expr}*nf.sf_pay_nat) / (nt.n_nat - {sub_expr}*nf.nf_nat)
                         ELSE yg.g_pay END
                )) / ((st.n_st - {sub_expr}*sf.nf_st) + {lam})
            ) AS r_pay,
            r.log_markup - (
                ((st.s_mk_st - {sub_expr}*sf.sf_mk_st) + {lam} * (
                    CASE WHEN (nt.n_nat - {sub_expr}*nf.nf_nat) > 0
                         THEN (nt.s_mk_nat - {sub_expr}*nf.sf_mk_nat) / (nt.n_nat - {sub_expr}*nf.nf_nat)
                         ELSE yg.g_mk END
                )) / ((st.n_st - {sub_expr}*sf.nf_st) + {lam})
            ) AS r_markup,
            r.log_spb - (
                ((st.s_spb_st - {sub_expr}*sf.sf_spb_st) + {lam} * (
                    CASE WHEN (nt.n_nat - {sub_expr}*nf.nf_nat) > 0
                         THEN (nt.s_spb_nat - {sub_expr}*nf.sf_spb_nat) / (nt.n_nat - {sub_expr}*nf.nf_nat)
                         ELSE yg.g_spb END
                )) / ((st.n_st - {sub_expr}*sf.nf_st) + {lam})
            ) AS r_spb,
            r.log_vol - (
                ((st.s_vol_st - {sub_expr}*sf.sf_vol_st) + {lam} * (
                    CASE WHEN (nt.n_nat - {sub_expr}*nf.nf_nat) > 0
                         THEN (nt.s_vol_nat - {sub_expr}*nf.sf_vol_nat) / (nt.n_nat - {sub_expr}*nf.nf_nat)
                         ELSE yg.g_vol END
                )) / ((st.n_st - {sub_expr}*sf.nf_st) + {lam})
            ) AS r_vol,
            -- Expected payment per bene for counterfactual dollar excess
            r.log_ppb - (
                ((st.s_ppb_st - {sub_expr}*sf.sf_ppb_st) + {lam} * (
                    CASE WHEN (nt.n_nat - {sub_expr}*nf.nf_nat) > 0
                         THEN (nt.s_ppb_nat - {sub_expr}*nf.sf_ppb_nat) / (nt.n_nat - {sub_expr}*nf.nf_nat)
                         ELSE yg.g_ppb END
                )) / ((st.n_st - {sub_expr}*sf.nf_st) + {lam})
            ) AS r_ppb,
            -- Upcoding residual within specialty x 4-char HCPCS family
            r.log_pay - (
                CASE WHEN (ft.n_fam - {sub_expr}*ff.nf_fam) > 0
                     THEN (ft.s_pay_fam - {sub_expr}*ff.sf_pay_fam) / (ft.n_fam - {sub_expr}*ff.nf_fam)
                     ELSE yg.g_pay END
            ) AS r_upcode,
            -- Line-level expected total payment = Tot_Benes * (exp(expected_log_ppb) - 1)
            r.Tot_Benes * GREATEST(EXP(
                ((st.s_ppb_st - {sub_expr}*sf.sf_ppb_st) + {lam} * (
                    CASE WHEN (nt.n_nat - {sub_expr}*nf.nf_nat) > 0
                         THEN (nt.s_ppb_nat - {sub_expr}*nf.sf_ppb_nat) / (nt.n_nat - {sub_expr}*nf.nf_nat)
                         ELSE yg.g_ppb END
                )) / ((st.n_st - {sub_expr}*sf.nf_st) + {lam})
            ) - 1.0, 0.0) AS exp_line_pay,
            -- Code rarity: inverse log frequency of HCPCS nationally
            LN(1.0 + 1000000.0 / GREATEST(nt.n_nat - {sub_expr}*nf.nf_nat, 1)) AS hcpcs_rarity
        FROM raw r
        JOIN nat_tot nt ON r.Year = nt.Year AND r.HCPCS_Cd = nt.HCPCS_Cd AND r.Place_Of_Srvc = nt.Place_Of_Srvc
        JOIN nat_fold nf ON r.Year = nf.Year AND r.HCPCS_Cd = nf.HCPCS_Cd AND r.Place_Of_Srvc = nf.Place_Of_Srvc AND r.fold_id = nf.fold_id
        JOIN st_tot st ON r.Year = st.Year AND r.HCPCS_Cd = st.HCPCS_Cd AND r.Place_Of_Srvc = st.Place_Of_Srvc AND r.State = st.State
        JOIN st_fold sf ON r.Year = sf.Year AND r.HCPCS_Cd = sf.HCPCS_Cd AND r.Place_Of_Srvc = sf.Place_Of_Srvc AND r.State = sf.State AND r.fold_id = sf.fold_id
        JOIN fam_tot ft ON r.Year = ft.Year AND r.Specialty = ft.Specialty AND r.hcpcs_fam = ft.hcpcs_fam AND r.Place_Of_Srvc = ft.Place_Of_Srvc
        JOIN fam_fold ff ON r.Year = ff.Year AND r.Specialty = ff.Specialty AND r.hcpcs_fam = ff.hcpcs_fam AND r.Place_Of_Srvc = ff.Place_Of_Srvc AND r.fold_id = ff.fold_id
        JOIN yr_glob yg ON r.Year = yg.Year
    ),
    prov_tot AS (
        SELECT Rndrng_NPI, Year, SUM(line_pay) AS sum_lp
        FROM scored GROUP BY Rndrng_NPI, Year
    )
    SELECT
        s.Rndrng_NPI,
        s.Year,
        -- Basic line-level structural summaries (also included in raw baseline!)
        COUNT(*) AS svc_n_lines,
        AVG(s.is_fac) AS fac_line_share,
        AVG(s.is_drug) AS drug_line_share,
        SUM(s.Tot_Srvcs) / GREATEST(SUM(s.Tot_Bene_Day_Srvcs), 1.0) AS svc_per_beneday,
        SUM(POWER(s.line_pay / GREATEST(pt.sum_lp, 1.0), 2)) AS hcpcs_hhi,
        MAX(s.line_pay / GREATEST(pt.sum_lp, 1.0)) AS max_hcpcs_pay_share,
        -- Micro Counterfactual Residual Aggregations
        AVG(s.r_chrg) AS micro_r_chrg_mean,
        MAX(s.r_chrg) AS micro_r_chrg_max,
        STDDEV_POP(s.r_chrg) AS micro_r_chrg_std,
        SUM(s.line_pay * s.r_chrg) / GREATEST(SUM(s.line_pay), 1.0) AS micro_r_chrg_wmean,

        AVG(s.r_pay) AS micro_r_pay_mean,
        MAX(s.r_pay) AS micro_r_pay_max,
        STDDEV_POP(s.r_pay) AS micro_r_pay_std,
        SUM(s.line_pay * s.r_pay) / GREATEST(SUM(s.line_pay), 1.0) AS micro_r_pay_wmean,

        AVG(s.r_markup) AS micro_r_markup_mean,
        MAX(s.r_markup) AS micro_r_markup_max,
        SUM(s.line_pay * s.r_markup) / GREATEST(SUM(s.line_pay), 1.0) AS micro_r_markup_wmean,

        AVG(s.r_spb) AS micro_r_spb_mean,
        MAX(s.r_spb) AS micro_r_spb_max,
        STDDEV_POP(s.r_spb) AS micro_r_spb_std,
        SUM(s.line_pay * s.r_spb) / GREATEST(SUM(s.line_pay), 1.0) AS micro_r_spb_wmean,

        AVG(s.r_vol) AS micro_r_vol_mean,
        MAX(s.r_vol) AS micro_r_vol_max,
        SUM(s.line_pay * s.r_vol) / GREATEST(SUM(s.line_pay), 1.0) AS micro_r_vol_wmean,

        AVG(s.r_ppb) AS micro_r_ppb_mean,
        MAX(s.r_ppb) AS micro_r_ppb_max,
        SUM(s.line_pay * s.r_ppb) / GREATEST(SUM(s.line_pay), 1.0) AS micro_r_ppb_wmean,

        AVG(s.r_upcode) AS micro_r_upcode_mean,
        MAX(s.r_upcode) AS micro_r_upcode_max,
        SUM(s.line_pay * s.r_upcode) / GREATEST(SUM(s.line_pay), 1.0) AS micro_r_upcode_wmean,

        AVG(CASE WHEN s.r_chrg > 0.5 THEN 1.0 ELSE 0.0 END) AS micro_frac_hi_chrg,
        AVG(CASE WHEN s.r_spb > 0.5 THEN 1.0 ELSE 0.0 END) AS micro_frac_hi_spb,
        AVG(CASE WHEN s.r_ppb > 0.5 THEN 1.0 ELSE 0.0 END) AS micro_frac_hi_ppb,
        AVG(CASE WHEN s.r_upcode > 0.3 THEN 1.0 ELSE 0.0 END) AS micro_frac_hi_upcode,

        SUM(s.line_pay * s.hcpcs_rarity) / GREATEST(SUM(s.line_pay), 1.0) AS micro_rarity_wmean,
        MAX(s.hcpcs_rarity) AS micro_rarity_max,

        SUM(s.exp_line_pay) AS micro_exp_tot_pay,
        SUM(s.line_pay) - SUM(s.exp_line_pay) AS micro_excess_dollars,
        LN(1.0 + SUM(s.line_pay)) - LN(1.0 + SUM(s.exp_line_pay)) AS micro_log_excess_pay
    FROM scored s
    JOIN prov_tot pt ON s.Rndrng_NPI = pt.Rndrng_NPI AND s.Year = pt.Year
    GROUP BY s.Rndrng_NPI, s.Year
    """
    return con.execute(sql).df()


def compute_hcpcs_tfidf_svd(svc_path: str, master_keys: pd.DataFrame, n_components: int = 24) -> pd.DataFrame:
    """
    Domain Baseline (Camp 4): Payment-weighted Provider x HCPCS TF-IDF + TruncatedSVD embeddings.
    Fit on 2022 data and transform both 2022 and 2023 cleanly (fast sparse matrix on ~19M rows).
    """
    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={min(os.cpu_count() or 8, 32)};")
    con.register("mk", master_keys[["Rndrng_NPI", "Year", "row_idx"]])

    # Keep HCPCS codes appearing at least 50 times across the dataset to keep sparse matrix clean
    edges = con.execute(f"""
        WITH freq AS (
            SELECT HCPCS_Cd FROM read_parquet('{svc_path}')
            GROUP BY HCPCS_Cd HAVING COUNT(*) >= 50
        ),
        agg AS (
            SELECT
                mk.row_idx,
                s.Year,
                s.HCPCS_Cd,
                LN(1.0 + SUM(GREATEST(COALESCE(s.Tot_Srvcs, 1.0), 1.0) * GREATEST(COALESCE(s.Avg_Mdcr_Pymt_Amt, 0.0), 0.0))) AS weight
            FROM read_parquet('{svc_path}') s
            INNER JOIN mk ON s.Rndrng_NPI = mk.Rndrng_NPI AND s.Year = mk.Year
            INNER JOIN freq f ON s.HCPCS_Cd = f.HCPCS_Cd
            GROUP BY mk.row_idx, s.Year, s.HCPCS_Cd
            HAVING weight > 1e-6
        )
        SELECT row_idx, Year, DENSE_RANK() OVER (ORDER BY HCPCS_Cd) - 1 AS col_idx, weight
        FROM agg
    """).df()

    n_rows = len(master_keys)
    n_cols = int(edges["col_idx"].max()) + 1
    X = sparse.csr_matrix(
        (edges["weight"].to_numpy(dtype=np.float32),
         (edges["row_idx"].to_numpy(dtype=np.int32), edges["col_idx"].to_numpy(dtype=np.int32))),
        shape=(n_rows, n_cols),
    )

    is_2022 = (master_keys["Year"].to_numpy() == 2022)
    tfidf = TfidfTransformer(sublinear_tf=False, norm="l2")
    tfidf.fit(X[is_2022])
    X_tfidf = tfidf.transform(X)

    svd = TruncatedSVD(n_components=n_components, random_state=SEED)
    svd.fit(X_tfidf[is_2022])
    Z_emb = svd.transform(X_tfidf).astype(np.float32)

    cols = [f"tfidf_svd_{i:02d}" for i in range(n_components)]
    out = pd.DataFrame(Z_emb, columns=cols)
    print(f"[TFIDF-SVD] Built {n_components}d embeddings on {n_cols:,} HCPCS codes "
          f"(explained var={svd.explained_variance_ratio_.sum():.3f}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def compute_macro_cf_residuals(
    df: pd.DataFrame,
    z_cols: list,
    cat_cols: list,
    y_targets: dict,
    fold_col: str = "cv_fold",
    y_label_col: str = "y_full",
    oot_mode: bool = False,
    in_sample: bool = False,
    prefix: str = "macro",
) -> pd.DataFrame:
    """
    Stage 1 Macro Provider-Level Cross-Fitted Counterfactual Normal Estimator (DML-style):
      Fit LightGBM Regressor f(Z) -> log(1 + Y_j) strictly on out-of-fold non-fraud providers
      (or strictly on 2022 non-fraud providers when oot_mode=True for 2023).
    """
    t0 = time.perf_counter()
    X_z = df[z_cols].copy()
    for c in cat_cols:
        X_z[c] = X_z[c].astype("category")

    folds = df[fold_col].to_numpy()
    y_lbl = df[y_label_col].to_numpy()
    years = df["Year"].to_numpy()
    spec = df["Rndrng_Prvdr_Type"].astype(str).to_numpy()
    unique_folds = sorted(np.unique(folds))

    out = pd.DataFrame(index=df.index)
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.06,
        "num_leaves": 63,
        "max_bin": 127,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 220,
        "n_jobs": min(os.cpu_count() or 8, 24),
        "random_state": SEED,
        "verbose": -1,
    }

    for tname, y_vals in y_targets.items():
        y_arr = np.asarray(y_vals, dtype=np.float64)
        pred = np.zeros(len(df), dtype=np.float64)

        if in_sample:
            mask_tr = (y_lbl == 0)
            model = lgb.LGBMRegressor(**lgb_params)
            model.fit(X_z.loc[mask_tr], y_arr[mask_tr])
            pred = model.predict(X_z)
        elif oot_mode:
            # 2022 gets 5-fold OOF within 2022 (using y_oot_train == 0);
            # 2023 gets predicted by full 2022 normal model (strictly zero 2023 data!)
            is22 = (years == 2022)
            is23 = (years == 2023)
            y_oot22 = df["y_oot_train"].to_numpy()
            for f in unique_folds:
                tr = is22 & (folds != f) & (y_oot22 == 0)
                va = is22 & (folds == f)
                model = lgb.LGBMRegressor(**lgb_params)
                model.fit(X_z.loc[tr], y_arr[tr])
                pred[va] = model.predict(X_z.loc[va])
            # Fit on all 2022 non-excluded to predict 2023
            tr_all22 = is22 & (y_oot22 == 0)
            model22 = lgb.LGBMRegressor(**lgb_params)
            model22.fit(X_z.loc[tr_all22], y_arr[tr_all22])
            pred[is23] = model22.predict(X_z.loc[is23])
        else:
            for f in unique_folds:
                tr = (folds != f) & (y_lbl == 0)
                va = (folds == f)
                model = lgb.LGBMRegressor(**lgb_params)
                model.fit(X_z.loc[tr], y_arr[tr])
                pred[va] = model.predict(X_z.loc[va])

        res = y_arr - pred
        out[f"{prefix}_pred_{tname}"] = pred.astype(np.float32)
        out[f"{prefix}_res_{tname}"] = res.astype(np.float32)

        # Specialty-normalized robust Z-score of residual (computed out-of-fold!)
        z_res = np.zeros(len(df), dtype=np.float64)
        tmp_s = pd.DataFrame({"spec": spec, "res": res, "fold": folds, "yr": years, "y": y_lbl})
        if oot_mode:
            base_stats = tmp_s[(tmp_s["yr"] == 2022) & (tmp_s["y"] == 0)].groupby("spec")["res"].agg(
                med="median",
                mad=lambda x: np.median(np.abs(x - np.median(x))) * 1.4826 + 1e-4,
            )
            g_med = float(np.median(res[(years == 2022) & (y_lbl == 0)]))
            g_mad = float(np.median(np.abs(res[(years == 2022) & (y_lbl == 0)] - g_med)) * 1.4826 + 1e-4)
            meds = tmp_s["spec"].map(base_stats["med"]).fillna(g_med).to_numpy()
            mads = tmp_s["spec"].map(base_stats["mad"]).fillna(g_mad).to_numpy()
            z_res = (res - meds) / mads
        else:
            for f in unique_folds:
                tr_df = tmp_s[(tmp_s["fold"] != f) & (tmp_s["y"] == 0)]
                st = tr_df.groupby("spec")["res"].agg(
                    med="median",
                    mad=lambda x: np.median(np.abs(x - np.median(x))) * 1.4826 + 1e-4,
                )
                g_med = float(tr_df["res"].median())
                g_mad = float(np.median(np.abs(tr_df["res"] - g_med)) * 1.4826 + 1e-4)
                va_idx = (folds == f)
                meds = tmp_s.loc[va_idx, "spec"].map(st["med"]).fillna(g_med).to_numpy()
                mads = tmp_s.loc[va_idx, "spec"].map(st["mad"]).fillna(g_mad).to_numpy()
                z_res[va_idx] = (res[va_idx] - meds) / mads

        out[f"{prefix}_zres_{tname}"] = np.clip(z_res, -15.0, 15.0).astype(np.float32)

        if tname == "pay":
            exp_dol = np.expm1(np.clip(pred, 0.0, 20.0))
            act_dol = np.expm1(np.clip(y_arr, 0.0, 20.0))
            out[f"{prefix}_exp_pay_dollars"] = exp_dol.astype(np.float32)
            out[f"{prefix}_excess_pay_dollars"] = (act_dol - exp_dol).astype(np.float32)

    print(f"[MACRO-CF:{prefix}] Built {len(y_targets)} targets (oot={oot_mode}, insample={in_sample}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def compute_naive_peer_residuals(df: pd.DataFrame, targets: dict) -> pd.DataFrame:
    """
    Ablation B1: Naive (Year, State, Specialty) out-of-fold mean & Z-score residual
    (simulating classical linear/peer-average expected billing audit rules).
    """
    out = pd.DataFrame(index=df.index)
    folds = df["cv_fold"].to_numpy()
    y_lbl = df["y_full"].to_numpy()
    key = (
        df["Year"].astype(str) + "_"
        + df["Rndrng_Prvdr_State_Abrvtn"].astype(str) + "_"
        + df["Rndrng_Prvdr_Type"].astype(str)
    )
    for tname, y_vals in targets.items():
        y_arr = np.asarray(y_vals, dtype=np.float64)
        res = np.zeros(len(df), dtype=np.float64)
        zres = np.zeros(len(df), dtype=np.float64)
        tmp = pd.DataFrame({"k": key, "y": y_arr, "f": folds, "lbl": y_lbl})
        for f in sorted(np.unique(folds)):
            tr = tmp[(tmp["f"] != f) & (tmp["lbl"] == 0)]
            st = tr.groupby("k")["y"].agg(m="mean", s="std")
            gm, gs = float(tr["y"].mean()), float(tr["y"].std() + 1e-4)
            va = (folds == f)
            ms = tmp.loc[va, "k"].map(st["m"]).fillna(gm).to_numpy()
            ss = tmp.loc[va, "k"].map(st["s"]).fillna(gs).replace(0, gs).to_numpy()
            res[va] = y_arr[va] - ms
            zres[va] = (y_arr[va] - ms) / (ss + 1e-4)
        out[f"naive_res_{tname}"] = res.astype(np.float32)
        out[f"naive_zres_{tname}"] = np.clip(zres, -15.0, 15.0).astype(np.float32)
    return out


def main():
    t_all = time.perf_counter()
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={min(os.cpu_count() or 8, 32)};")

    # 1. Ensure combined Service Parquet exists
    svc_comb = os.path.join(DATA_DIR, "CMS_PartB_Svc_2022_2023.parquet")
    if not os.path.exists(svc_comb):
        con.execute(f"""
            COPY (
                SELECT * FROM '{os.path.join(DATA_DIR, "CMS_PartB_Svc_2022.parquet")}'
                UNION ALL
                SELECT * FROM '{os.path.join(DATA_DIR, "CMS_PartB_Svc_2023.parquet")}'
            ) TO '{svc_comb}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

    # 2. Load 2022 & 2023 Provider Case-Mix tables + construct leakage-free LEIE labels
    leie_pq = os.path.join(DATA_DIR, "LEIE_UPDATED.parquet")
    prov22 = os.path.join(DATA_DIR, "CMS_PartB_Prov_2022.parquet")
    prov23 = os.path.join(DATA_DIR, "CMS_PartB_Prov_2023.parquet")

    # Find common columns between Prov 2022 and Prov 2023
    cols22 = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{prov22}'").fetchall()]
    cols23 = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{prov23}'").fetchall()]
    common_cols = [c for c in cols22 if c in cols23]
    col_sql = ", ".join(common_cols)

    df = con.execute(f"""
        WITH prov_all AS (
            SELECT {col_sql} FROM '{prov22}'
            UNION ALL
            SELECT {col_sql} FROM '{prov23}'
        ),
        leie_fraud AS (
            SELECT
                NPI,
                MIN(TRY_CAST(EXCLDATE AS INTEGER)) AS first_excl_date,
                MAX(CASE WHEN REINDATE = '00000000' THEN 99999999 ELSE COALESCE(TRY_CAST(REINDATE AS INTEGER), 99999999) END) AS rein_date,
                ANY_VALUE(EXCLTYPE) AS excl_type
            FROM '{leie_pq}'
            WHERE LENGTH(NPI) = 10 AND NPI != '0000000000'
              AND EXCLTYPE IN {FRAUD_CODES_SQL}
              AND TRY_CAST(EXCLDATE AS INTEGER) IS NOT NULL
            GROUP BY NPI
        )
        SELECT
            p.*,
            l.first_excl_date,
            l.excl_type,
            -- Track A label: excluded during or after billing year (and not already reinstated before billing year)
            CASE
                WHEN l.NPI IS NOT NULL
                 AND l.first_excl_date >= p.Year * 10000 + 101
                 AND l.rein_date > p.Year * 10000 + 1231
                THEN 1 ELSE 0
            END AS y_full,
            -- Flag providers already excluded BEFORE this billing year (to filter out invalid pre-excluded rows)
            CASE
                WHEN l.NPI IS NOT NULL
                 AND l.first_excl_date < p.Year * 10000 + 101
                 AND l.rein_date > p.Year * 10000 + 101
                THEN 1 ELSE 0
            END AS pre_excluded,
            -- Track B OOT Train (2022): ONLY exclusions known by end of 2024 (20220101..20241231)
            -- Reflects real-world 1-2 yr federal Medicare prosecution lag (173 historical positives)
            CASE
                WHEN p.Year = 2022 AND l.NPI IS NOT NULL
                 AND l.first_excl_date BETWEEN 20220101 AND 20241231
                THEN 1 ELSE 0
            END AS y_oot_train,
            -- Track B OOT Test (2023): brand-new future exclusions caught in 2025..2026 (235 unseen positives)
            CASE
                WHEN p.Year = 2023 AND l.NPI IS NOT NULL
                 AND l.first_excl_date >= 20250101
                THEN 1 ELSE 0
            END AS y_oot_test,
            -- Exclude from 2023 OOT test if already caught by end of 2024 (zero positive NPI overlap!)
            CASE
                WHEN p.Year = 2023 AND l.NPI IS NOT NULL
                 AND l.first_excl_date <= 20241231
                THEN 1 ELSE 0
            END AS caught_by_2024
        FROM prov_all p
        LEFT JOIN leie_fraud l ON p.Rndrng_NPI = l.NPI
    """).df()

    n_pre = int(df["pre_excluded"].sum())
    df = df[df["pre_excluded"] == 0].reset_index(drop=True)
    df["row_idx"] = np.arange(len(df), dtype=np.int32)
    print(
        f"[PROV LOADED] {len(df):,} provider-year rows (dropped {n_pre} pre-excluded) | "
        f"2022 pos={int(df.loc[df.Year==2022, 'y_full'].sum())}, "
        f"2023 pos={int(df.loc[df.Year==2023, 'y_full'].sum())} | "
        f"OOT 2022 train pos (excl<=2024)={int(df.loc[df.Year==2022, 'y_oot_train'].sum())}, "
        f"OOT 2023 future pos (excl>=2025)={int(df.loc[(df.Year==2023) & (df.caught_by_2024==0), 'y_oot_test'].sum())}",
        flush=True,
    )

    # 3. Assign deterministic NPI-grouped stratified folds in O(N) (<1s for 1.35M unique NPIs!)
    npi_df = df.groupby("Rndrng_NPI", sort=False)["y_full"].max().reset_index()
    for k_val, col_name in [(5, "cv_fold"), (3, "cv_fold_k3"), (10, "cv_fold_k10")]:
        skf = StratifiedKFold(n_splits=k_val, shuffle=True, random_state=SEED)
        npi_folds = np.zeros(len(npi_df), dtype=np.int8)
        for fi, (_, vi) in enumerate(skf.split(npi_df, npi_df["y_full"])):
            npi_folds[vi] = fi
        fmap = pd.Series(npi_folds, index=npi_df["Rndrng_NPI"].values)
        df[col_name] = df["Rndrng_NPI"].map(fmap).to_numpy(dtype=np.int8)
    print(f"[FOLDS ASSIGNED] 1,35M unique NPIs stratified across K=3, 5, 10 cleanly.", flush=True)

    # Cache each heavy intermediate table to avoid ever recomputing on rerun
    cache_dir = os.path.join(DATA_DIR, "cache_feat")
    os.makedirs(cache_dir, exist_ok=True)

    p_moof = os.path.join(cache_dir, "micro_oof.parquet")
    p_mins = os.path.join(cache_dir, "micro_ins.parquet")
    fold_map = df[["Rndrng_NPI", "Year", "cv_fold"]].copy()
    if os.path.exists(p_moof):
        micro_oof = pd.read_parquet(p_moof)
        print(f"[CACHE HIT] micro_oof ({len(micro_oof):,})", flush=True)
    else:
        t_m = time.perf_counter()
        micro_oof = compute_micro_residuals_duckdb(svc_comb, fold_map, k_folds=5, lam=20.0, in_sample=False)
        micro_oof.to_parquet(p_moof, index=False)
        print(f"[MICRO-OOF] Computed on ~19M rows -> {len(micro_oof):,} provider-years in {time.perf_counter()-t_m:.1f}s", flush=True)

    if os.path.exists(p_mins):
        micro_ins = pd.read_parquet(p_mins)
        print(f"[CACHE HIT] micro_ins ({len(micro_ins):,})", flush=True)
    else:
        micro_ins = compute_micro_residuals_duckdb(svc_comb, fold_map, k_folds=5, lam=20.0, in_sample=True)
        micro_ins_keep = ["Rndrng_NPI", "Year"] + [c for c in micro_ins.columns if c.startswith("micro_")]
        micro_ins = micro_ins[micro_ins_keep].rename(
            columns={c: c.replace("micro_", "micro_ins_") for c in micro_ins_keep if c.startswith("micro_")}
        )
        micro_ins.to_parquet(p_mins, index=False)

    df = df.merge(micro_oof, on=["Rndrng_NPI", "Year"], how="left")
    df = df.merge(micro_ins, on=["Rndrng_NPI", "Year"], how="left")

    # 5. Engineer clean Base Provider + Case-Mix features (used by ALL models fairly)
    eps = 1.0
    benes = np.maximum(df["Tot_Benes"].fillna(1.0).to_numpy(dtype=np.float64), 1.0)
    srvcs = np.maximum(df["Tot_Srvcs"].fillna(1.0).to_numpy(dtype=np.float64), 1.0)
    chrg = np.maximum(df["Tot_Sbmtd_Chrg"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    alowd = np.maximum(df["Tot_Mdcr_Alowd_Amt"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    pay = np.maximum(df["Tot_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    stdzd = np.maximum(df["Tot_Mdcr_Stdzd_Amt"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    drug_pay = np.maximum(df["Drug_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    med_pay = np.maximum(df["Med_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)

    df["log_tot_benes"] = np.log1p(benes).astype(np.float32)
    df["log_tot_srvcs"] = np.log1p(srvcs).astype(np.float32)
    df["log_tot_chrg"] = np.log1p(chrg).astype(np.float32)
    df["log_tot_alowd"] = np.log1p(alowd).astype(np.float32)
    df["log_tot_pay"] = np.log1p(pay).astype(np.float32)
    df["log_tot_stdzd"] = np.log1p(stdzd).astype(np.float32)
    df["log_drug_pay"] = np.log1p(drug_pay).astype(np.float32)
    df["log_med_pay"] = np.log1p(med_pay).astype(np.float32)
    df["log_tot_hcpcs"] = np.log1p(np.maximum(df["Tot_HCPCS_Cds"].fillna(1.0).to_numpy(), 0.0)).astype(np.float32)

    df["srvcs_per_bene"] = (srvcs / benes).astype(np.float32)
    df["log_srvcs_per_bene"] = np.log1p(srvcs / benes).astype(np.float32)
    df["pay_per_bene"] = (pay / benes).astype(np.float32)
    df["log_pay_per_bene"] = np.log1p(pay / benes).astype(np.float32)
    df["pay_per_srvc"] = (pay / srvcs).astype(np.float32)
    df["chrg_to_alowd_ratio"] = ((chrg + eps) / (alowd + eps)).astype(np.float32)
    df["pay_to_chrg_ratio"] = ((pay + eps) / (chrg + eps)).astype(np.float32)
    df["drug_pay_share"] = (drug_pay / np.maximum(pay, 1.0)).astype(np.float32)
    df["stdzd_to_pay_ratio"] = ((stdzd + eps) / (pay + eps)).astype(np.float32)

    # Beneficiary demographic & clinical case-mix ratios
    for cnt_col, new_col in [
        ("Bene_Age_LT_65_Cnt", "bene_lt65_share"),
        ("Bene_Age_65_74_Cnt", "bene_65_74_share"),
        ("Bene_Age_75_84_Cnt", "bene_75_84_share"),
        ("Bene_Age_GT_84_Cnt", "bene_gt84_share"),
        ("Bene_Feml_Cnt", "bene_feml_share"),
        ("Bene_Dual_Cnt", "bene_dual_share"),
    ]:
        if cnt_col in df.columns:
            df[new_col] = (df[cnt_col].fillna(0.0).to_numpy() / benes).clip(0.0, 1.0).astype(np.float32)

    cc_cols = [c for c in df.columns if c.startswith("Bene_CC_")]
    for c in cc_cols:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    cat_cols = [c for c in ["Rndrng_Prvdr_Type", "Rndrng_Prvdr_State_Abrvtn", "Rndrng_Prvdr_Ent_Cd", "Rndrng_Prvdr_Gndr"] if c in df.columns]
    for c in cat_cols:
        df[c] = df[c].fillna("UNK").astype(str)

    # Clean numeric NaNs
    for c in ["Rndrng_Prvdr_RUCA", "Bene_Avg_Age", "Bene_Avg_Risk_Scre", "fac_line_share",
              "drug_line_share", "svc_per_beneday", "hcpcs_hhi", "max_hcpcs_pay_share", "svc_n_lines"]:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median()).astype(np.float32)

    # 6. Define Legitimate Confounders Z (for Macro Counterfactual Expected Billing)
    z_cols = [
        "Rndrng_Prvdr_Type", "Rndrng_Prvdr_State_Abrvtn", "Rndrng_Prvdr_Ent_Cd", "Rndrng_Prvdr_Gndr",
        "Rndrng_Prvdr_RUCA", "log_tot_benes", "log_tot_hcpcs",
        "fac_line_share", "drug_line_share",
        "Bene_Avg_Age", "Bene_Avg_Risk_Scre",
        "bene_lt65_share", "bene_65_74_share", "bene_75_84_share", "bene_gt84_share",
        "bene_feml_share", "bene_dual_share",
    ] + cc_cols
    z_cols = [c for c in z_cols if c in df.columns]

    # Macro billing targets Y (to residualize against Z)
    y_targets = {
        "pay": df["log_tot_pay"].to_numpy(),
        "chrg": df["log_tot_chrg"].to_numpy(),
        "alowd": df["log_tot_alowd"].to_numpy(),
        "srvcs": df["log_tot_srvcs"].to_numpy(),
        "ppb": df["log_pay_per_bene"].to_numpy(),
        "spb": df["log_srvcs_per_bene"].to_numpy(),
    }

    # 7. Compute Naive State x Specialty Peer Residuals (Ablation B1)
    naive_df = compute_naive_peer_residuals(df, y_targets)

    # 8. Compute Macro Cross-Fitted Counterfactual Residuals (with disk cache)
    def load_or_build(path, fn):
        if os.path.exists(path):
            print(f"[CACHE HIT] {os.path.basename(path)}", flush=True)
            return pd.read_parquet(path)
        res = fn()
        res.to_parquet(path, index=False)
        return res

    macro_cv = load_or_build(
        os.path.join(cache_dir, "macro_cv.parquet"),
        lambda: compute_macro_cf_residuals(df, z_cols, cat_cols, y_targets, fold_col="cv_fold", y_label_col="y_full", oot_mode=False, in_sample=False, prefix="macro"),
    )
    macro_oot = load_or_build(
        os.path.join(cache_dir, "macro_oot.parquet"),
        lambda: compute_macro_cf_residuals(df, z_cols, cat_cols, y_targets, fold_col="cv_fold", y_label_col="y_oot_train", oot_mode=True, in_sample=False, prefix="macro_oot"),
    )
    macro_ins = load_or_build(
        os.path.join(cache_dir, "macro_ins.parquet"),
        lambda: compute_macro_cf_residuals(df, z_cols, cat_cols, y_targets, fold_col="cv_fold", y_label_col="y_full", oot_mode=False, in_sample=True, prefix="macro_ins"),
    )

    # 9. Compute Domain Baseline: HCPCS TF-IDF + SVD Embeddings
    tfidf_df = load_or_build(
        os.path.join(cache_dir, "tfidf_svd.parquet"),
        lambda: compute_hcpcs_tfidf_svd(svc_comb, df[["Rndrng_NPI", "Year", "row_idx"]], n_components=24),
    )

    # Concatenate everything cleanly
    master = pd.concat([df, naive_df, macro_cv, macro_oot, macro_ins, tfidf_df], axis=1)

    # Fill any remaining micro residual NaNs (rare providers with suppressed service lines) with 0
    micro_all_cols = [c for c in master.columns if c.startswith("micro_")]
    master[micro_all_cols] = master[micro_all_cols].fillna(0.0).astype(np.float32)

    out_pq = os.path.join(DATA_DIR, "features_master.parquet")
    master.to_parquet(out_pq, index=False)

    # Save exact feature group schema JSON so all downstream scripts stay 100% synchronized
    raw_base_cols = [
        "Rndrng_Prvdr_Type", "Rndrng_Prvdr_State_Abrvtn", "Rndrng_Prvdr_Ent_Cd", "Rndrng_Prvdr_Gndr",
        "Rndrng_Prvdr_RUCA", "log_tot_benes", "log_tot_srvcs", "log_tot_chrg", "log_tot_alowd",
        "log_tot_pay", "log_tot_stdzd", "log_drug_pay", "log_med_pay", "log_tot_hcpcs",
        "srvcs_per_bene", "log_srvcs_per_bene", "pay_per_bene", "log_pay_per_bene", "pay_per_srvc",
        "chrg_to_alowd_ratio", "pay_to_chrg_ratio", "drug_pay_share", "stdzd_to_pay_ratio",
        "fac_line_share", "drug_line_share", "svc_per_beneday", "hcpcs_hhi", "max_hcpcs_pay_share",
        "svc_n_lines", "Bene_Avg_Age", "Bene_Avg_Risk_Scre",
        "bene_lt65_share", "bene_65_74_share", "bene_75_84_share", "bene_gt84_share",
        "bene_feml_share", "bene_dual_share",
    ] + cc_cols
    raw_base_cols = [c for c in raw_base_cols if c in master.columns]

    micro_oof_cols = [c for c in micro_oof.columns if c.startswith("micro_") and c != "micro_exp_tot_pay"]
    micro_ins_cols = [c for c in micro_ins.columns if c.startswith("micro_ins_") and c != "micro_ins_exp_tot_pay"]
    macro_cv_cols = [c for c in macro_cv.columns if ("_res_" in c or "_zres_" in c or "excess_pay" in c)]
    macro_oot_cols = [c for c in macro_oot.columns if ("_res_" in c or "_zres_" in c or "excess_pay" in c)]
    macro_ins_cols = [c for c in macro_ins.columns if ("_res_" in c or "_zres_" in c or "excess_pay" in c)]
    naive_cols = list(naive_df.columns)
    tfidf_cols = list(tfidf_df.columns)

    schema = {
        "n_rows": int(len(master)),
        "cat_cols": cat_cols,
        "z_cols": z_cols,
        "raw_base_cols": raw_base_cols,
        "naive_cols": naive_cols,
        "micro_oof_cols": micro_oof_cols,
        "micro_ins_cols": micro_ins_cols,
        "macro_cv_cols": macro_cv_cols,
        "macro_oot_cols": macro_oot_cols,
        "macro_ins_cols": macro_ins_cols,
        "tfidf_cols": tfidf_cols,
    }
    with open(os.path.join(RESULTS_DIR, "feature_schema.json"), "w") as f:
        json.dump(schema, f, indent=2)

    print(f"[DONE] Saved {out_pq} ({os.path.getsize(out_pq)/1e6:.1f} MB) in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
