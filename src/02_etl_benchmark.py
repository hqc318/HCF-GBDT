"""
Step 2 (RQ1): Big Data Parallel ETL & Claim-Line Cross-Fitted Counterfactual Residual Benchmark.
Compares Pandas (single-threaded), DuckDB (vectorized multi-core), and PySpark (distributed engine)
on the exact Claim-Line Out-of-Fold Empirical Bayes Counterfactual Residual pipeline across:
  (A) Data scale scaling: 2M, 5M, 10M, and Full (~19M) claim-line rows
  (B) Core/thread scaling on Full data: 1, 4, 8, 16, 32 cores
Each benchmark runs in an isolated child subprocess so wall-clock time and peak RSS memory are exact.
"""
import os
import sys
import json
import time
import subprocess
import resource
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HCF_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RESULTS_DIR = os.environ.get("HCF_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
PYTHON_BIN = sys.executable
JAVA_HOME = os.environ.get("JAVA_HOME", "")

LAMBDA_EB = 20.0
K_FOLDS = 5


def get_peak_rss_gb() -> float:
    # On Linux ru_maxrss is in kilobytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def run_duckdb_worker(svc_path: str, n_rows: int, threads: int, save_check_path: str = ""):
    import duckdb
    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads};")
    limit_clause = f"LIMIT {n_rows}" if n_rows > 0 else ""

    sql = f"""
    WITH raw AS (
        SELECT
            Rndrng_NPI,
            Year,
            Rndrng_Prvdr_State_Abrvtn AS State,
            HCPCS_Cd,
            Place_Of_Srvc,
            GREATEST(COALESCE(Tot_Benes, 1.0), 1.0) AS Tot_Benes,
            GREATEST(COALESCE(Tot_Srvcs, 1.0), 1.0) AS Tot_Srvcs,
            GREATEST(COALESCE(Avg_Sbmtd_Chrg, 0.0), 0.0) AS Avg_Sbmtd_Chrg,
            GREATEST(COALESCE(Avg_Mdcr_Alowd_Amt, 0.0), 0.0) AS Avg_Mdcr_Alowd_Amt,
            GREATEST(COALESCE(Avg_Mdcr_Pymt_Amt, 0.0), 0.0) AS Avg_Mdcr_Pymt_Amt,
            ABS(HASH(Rndrng_NPI)) % {K_FOLDS} AS fold_id,
            LN(1.0 + GREATEST(COALESCE(Avg_Sbmtd_Chrg, 0.0), 0.0)) AS log_chrg,
            LN(1.0 + GREATEST(COALESCE(Avg_Mdcr_Pymt_Amt, 0.0), 0.0)) AS log_pay,
            LN(1.0 + GREATEST(COALESCE(Tot_Srvcs, 1.0), 1.0) / GREATEST(COALESCE(Tot_Benes, 1.0), 1.0)) AS log_spb,
            GREATEST(COALESCE(Tot_Srvcs, 1.0), 1.0) * GREATEST(COALESCE(Avg_Mdcr_Pymt_Amt, 0.0), 0.0) AS line_pay
        FROM read_parquet('{svc_path}')
        {limit_clause}
    ),
    nat_tot AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc,
               COUNT(*) AS n_nat, SUM(log_chrg) AS s_chrg_nat, SUM(log_pay) AS s_pay_nat, SUM(log_spb) AS s_spb_nat
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc
    ),
    nat_fold AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc, fold_id,
               COUNT(*) AS nf_nat, SUM(log_chrg) AS sf_chrg_nat, SUM(log_pay) AS sf_pay_nat, SUM(log_spb) AS sf_spb_nat
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc, fold_id
    ),
    st_tot AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc, State,
               COUNT(*) AS n_st, SUM(log_chrg) AS s_chrg_st, SUM(log_pay) AS s_pay_st, SUM(log_spb) AS s_spb_st
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc, State
    ),
    st_fold AS (
        SELECT Year, HCPCS_Cd, Place_Of_Srvc, State, fold_id,
               COUNT(*) AS nf_st, SUM(log_chrg) AS sf_chrg_st, SUM(log_pay) AS sf_pay_st, SUM(log_spb) AS sf_spb_st
        FROM raw GROUP BY Year, HCPCS_Cd, Place_Of_Srvc, State, fold_id
    ),
    scored AS (
        SELECT
            r.Rndrng_NPI,
            r.Year,
            r.line_pay,
            r.log_chrg - (
                ((st.s_chrg_st - sf.sf_chrg_st) + {LAMBDA_EB} * ((nt.s_chrg_nat - nf.sf_chrg_nat) / GREATEST(nt.n_nat - nf.nf_nat, 1)))
                / ((st.n_st - sf.nf_st) + {LAMBDA_EB})
            ) AS res_chrg,
            r.log_pay - (
                ((st.s_pay_st - sf.sf_pay_st) + {LAMBDA_EB} * ((nt.s_pay_nat - nf.sf_pay_nat) / GREATEST(nt.n_nat - nf.nf_nat, 1)))
                / ((st.n_st - sf.nf_st) + {LAMBDA_EB})
            ) AS res_pay,
            r.log_spb - (
                ((st.s_spb_st - sf.sf_spb_st) + {LAMBDA_EB} * ((nt.s_spb_nat - nf.sf_spb_nat) / GREATEST(nt.n_nat - nf.nf_nat, 1)))
                / ((st.n_st - sf.nf_st) + {LAMBDA_EB})
            ) AS res_spb
        FROM raw r
        JOIN nat_tot nt ON r.Year = nt.Year AND r.HCPCS_Cd = nt.HCPCS_Cd AND r.Place_Of_Srvc = nt.Place_Of_Srvc
        JOIN nat_fold nf ON r.Year = nf.Year AND r.HCPCS_Cd = nf.HCPCS_Cd AND r.Place_Of_Srvc = nf.Place_Of_Srvc AND r.fold_id = nf.fold_id
        JOIN st_tot st ON r.Year = st.Year AND r.HCPCS_Cd = st.HCPCS_Cd AND r.Place_Of_Srvc = st.Place_Of_Srvc AND r.State = st.State
        JOIN st_fold sf ON r.Year = sf.Year AND r.HCPCS_Cd = sf.HCPCS_Cd AND r.Place_Of_Srvc = sf.Place_Of_Srvc AND r.State = sf.State AND r.fold_id = sf.fold_id
    )
    SELECT
        Rndrng_NPI,
        Year,
        COUNT(*) AS n_lines,
        SUM(line_pay) AS tot_line_pay,
        AVG(res_chrg) AS mean_res_chrg,
        AVG(res_pay) AS mean_res_pay,
        AVG(res_spb) AS mean_res_spb,
        MAX(res_pay) AS max_res_pay,
        SUM(line_pay * res_pay) / GREATEST(SUM(line_pay), 1.0) AS wmean_res_pay
    FROM scored
    GROUP BY Rndrng_NPI, Year
    """
    df = con.execute(sql).df()
    dt = time.perf_counter() - t0
    if save_check_path:
        df.sort_values(["Rndrng_NPI", "Year"]).head(1000).to_parquet(save_check_path, index=False)
    print(json.dumps({
        "engine": "DuckDB",
        "rows_in": n_rows,
        "threads": threads,
        "rows_out": len(df),
        "elapsed_sec": round(dt, 3),
        "peak_rss_gb": round(get_peak_rss_gb(), 3),
        "mean_res_pay_chk": round(float(df["mean_res_pay"].mean()), 6),
    }))


def run_pandas_worker(svc_path: str, n_rows: int, threads: int, save_check_path: str = ""):
    import pandas as pd
    import pyarrow.parquet as pq
    t0 = time.perf_counter()
    cols = [
        "Rndrng_NPI", "Year", "Rndrng_Prvdr_State_Abrvtn", "HCPCS_Cd", "Place_Of_Srvc",
        "Tot_Benes", "Tot_Srvcs", "Avg_Sbmtd_Chrg", "Avg_Mdcr_Pymt_Amt",
    ]
    if n_rows > 0:
        pf = pq.ParquetFile(svc_path)
        batches = []
        acc = 0
        for batch in pf.iter_batches(batch_size=500_000, columns=cols):
            batches.append(batch.to_pandas())
            acc += len(batch)
            if acc >= n_rows:
                break
        df = pd.concat(batches, ignore_index=True).iloc[:n_rows].copy()
    else:
        df = pd.read_parquet(svc_path, columns=cols)

    df.rename(columns={"Rndrng_Prvdr_State_Abrvtn": "State"}, inplace=True)
    benes = np.maximum(df["Tot_Benes"].fillna(1.0).to_numpy(dtype=np.float64), 1.0)
    srvcs = np.maximum(df["Tot_Srvcs"].fillna(1.0).to_numpy(dtype=np.float64), 1.0)
    chrg = np.maximum(df["Avg_Sbmtd_Chrg"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    pay = np.maximum(df["Avg_Mdcr_Pymt_Amt"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)

    df["log_chrg"] = np.log1p(chrg)
    df["log_pay"] = np.log1p(pay)
    df["log_spb"] = np.log1p(srvcs / benes)
    df["line_pay"] = srvcs * pay
    df["fold_id"] = (pd.util.hash_pandas_object(df["Rndrng_NPI"], index=False).to_numpy(dtype=np.uint64) % K_FOLDS).astype(np.int8)

    nat_keys = ["Year", "HCPCS_Cd", "Place_Of_Srvc"]
    st_keys = ["Year", "HCPCS_Cd", "Place_Of_Srvc", "State"]

    # Out-of-fold exact subtraction via transform (fast vectorized pandas)
    for prefix, keys in [("nat", nat_keys), ("st", st_keys)]:
        g_tot = df.groupby(keys, sort=False)
        g_fld = df.groupby(keys + ["fold_id"], sort=False)
        df[f"n_{prefix}_oof"] = g_tot["log_pay"].transform("count") - g_fld["log_pay"].transform("count")
        for col in ["log_chrg", "log_pay", "log_spb"]:
            df[f"s_{col}_{prefix}_oof"] = g_tot[col].transform("sum") - g_fld[col].transform("sum")

    for col, rname in [("log_chrg", "res_chrg"), ("log_pay", "res_pay"), ("log_spb", "res_spb")]:
        nat_mean = df[f"s_{col}_nat_oof"] / np.maximum(df["n_nat_oof"], 1)
        eb_pred = (df[f"s_{col}_st_oof"] + LAMBDA_EB * nat_mean) / (df["n_st_oof"] + LAMBDA_EB)
        df[rname] = df[col] - eb_pred

    df["w_res_pay"] = df["line_pay"] * df["res_pay"]
    out = df.groupby(["Rndrng_NPI", "Year"], sort=False).agg(
        n_lines=("line_pay", "count"),
        tot_line_pay=("line_pay", "sum"),
        mean_res_chrg=("res_chrg", "mean"),
        mean_res_pay=("res_pay", "mean"),
        mean_res_spb=("res_spb", "mean"),
        max_res_pay=("res_pay", "max"),
        w_res_pay_sum=("w_res_pay", "sum"),
    ).reset_index()
    out["wmean_res_pay"] = out["w_res_pay_sum"] / np.maximum(out["tot_line_pay"], 1.0)
    dt = time.perf_counter() - t0
    if save_check_path:
        out.sort_values(["Rndrng_NPI", "Year"]).head(1000).to_parquet(save_check_path, index=False)
    print(json.dumps({
        "engine": "Pandas",
        "rows_in": n_rows if n_rows > 0 else len(df),
        "threads": 1,
        "rows_out": len(out),
        "elapsed_sec": round(dt, 3),
        "peak_rss_gb": round(get_peak_rss_gb(), 3),
        "mean_res_pay_chk": round(float(out["mean_res_pay"].mean()), 6),
    }))


def run_pyspark_worker(svc_path: str, n_rows: int, threads: int, save_check_path: str = ""):
    if JAVA_HOME:
        os.environ["JAVA_HOME"] = JAVA_HOME
    os.environ["PYSPARK_PYTHON"] = PYTHON_BIN
    os.environ["PYSPARK_DRIVER_PYTHON"] = PYTHON_BIN
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    from pyspark.sql import SparkSession, functions as F

    spark = (
        SparkSession.builder
        .master(f"local[{threads}]")
        .appName(f"CMS_HCF_ETL_{threads}c_{n_rows}")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "32g"))
        .config("spark.sql.shuffle.partitions", str(max(threads * 4, 32)))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    # Start timer after JVM startup? Record both compute_sec (pure ETL) and total_sec (incl. JVM)
    t_compute = time.perf_counter()
    df = spark.read.parquet(svc_path).select(
        "Rndrng_NPI", "Year", F.col("Rndrng_Prvdr_State_Abrvtn").alias("State"),
        "HCPCS_Cd", "Place_Of_Srvc", "Tot_Benes", "Tot_Srvcs",
        "Avg_Sbmtd_Chrg", "Avg_Mdcr_Pymt_Amt",
    )
    if n_rows > 0:
        df = df.limit(n_rows)

    raw = (
        df.withColumn("Tot_Benes", F.greatest(F.coalesce(F.col("Tot_Benes"), F.lit(1.0)), F.lit(1.0)))
        .withColumn("Tot_Srvcs", F.greatest(F.coalesce(F.col("Tot_Srvcs"), F.lit(1.0)), F.lit(1.0)))
        .withColumn("Avg_Sbmtd_Chrg", F.greatest(F.coalesce(F.col("Avg_Sbmtd_Chrg"), F.lit(0.0)), F.lit(0.0)))
        .withColumn("Avg_Mdcr_Pymt_Amt", F.greatest(F.coalesce(F.col("Avg_Mdcr_Pymt_Amt"), F.lit(0.0)), F.lit(0.0)))
        .withColumn("fold_id", F.pmod(F.abs(F.hash(F.col("Rndrng_NPI"))), F.lit(K_FOLDS)))
        .withColumn("log_chrg", F.log1p(F.col("Avg_Sbmtd_Chrg")))
        .withColumn("log_pay", F.log1p(F.col("Avg_Mdcr_Pymt_Amt")))
        .withColumn("log_spb", F.log1p(F.col("Tot_Srvcs") / F.col("Tot_Benes")))
        .withColumn("line_pay", F.col("Tot_Srvcs") * F.col("Avg_Mdcr_Pymt_Amt"))
        .cache()
    )

    nat_tot = raw.groupBy("Year", "HCPCS_Cd", "Place_Of_Srvc").agg(
        F.count("*").alias("n_nat"),
        F.sum("log_chrg").alias("s_chrg_nat"),
        F.sum("log_pay").alias("s_pay_nat"),
        F.sum("log_spb").alias("s_spb_nat"),
    )
    nat_fold = raw.groupBy("Year", "HCPCS_Cd", "Place_Of_Srvc", "fold_id").agg(
        F.count("*").alias("nf_nat"),
        F.sum("log_chrg").alias("sf_chrg_nat"),
        F.sum("log_pay").alias("sf_pay_nat"),
        F.sum("log_spb").alias("sf_spb_nat"),
    )
    st_tot = raw.groupBy("Year", "HCPCS_Cd", "Place_Of_Srvc", "State").agg(
        F.count("*").alias("n_st"),
        F.sum("log_chrg").alias("s_chrg_st"),
        F.sum("log_pay").alias("s_pay_st"),
        F.sum("log_spb").alias("s_spb_st"),
    )
    st_fold = raw.groupBy("Year", "HCPCS_Cd", "Place_Of_Srvc", "State", "fold_id").agg(
        F.count("*").alias("nf_st"),
        F.sum("log_chrg").alias("sf_chrg_st"),
        F.sum("log_pay").alias("sf_pay_st"),
        F.sum("log_spb").alias("sf_spb_st"),
    )

    joined = (
        raw
        .join(nat_tot, ["Year", "HCPCS_Cd", "Place_Of_Srvc"])
        .join(nat_fold, ["Year", "HCPCS_Cd", "Place_Of_Srvc", "fold_id"])
        .join(st_tot, ["Year", "HCPCS_Cd", "Place_Of_Srvc", "State"])
        .join(st_fold, ["Year", "HCPCS_Cd", "Place_Of_Srvc", "State", "fold_id"])
    )

    lam = F.lit(LAMBDA_EB)
    n_nat_oof = F.greatest(F.col("n_nat") - F.col("nf_nat"), F.lit(1))
    n_st_oof = F.col("n_st") - F.col("nf_st")

    scored = (
        joined
        .withColumn("res_chrg", F.col("log_chrg") - ((F.col("s_chrg_st") - F.col("sf_chrg_st")) + lam * ((F.col("s_chrg_nat") - F.col("sf_chrg_nat")) / n_nat_oof)) / (n_st_oof + lam))
        .withColumn("res_pay", F.col("log_pay") - ((F.col("s_pay_st") - F.col("sf_pay_st")) + lam * ((F.col("s_pay_nat") - F.col("sf_pay_nat")) / n_nat_oof)) / (n_st_oof + lam))
        .withColumn("res_spb", F.col("log_spb") - ((F.col("s_spb_st") - F.col("sf_spb_st")) + lam * ((F.col("s_spb_nat") - F.col("sf_spb_nat")) / n_nat_oof)) / (n_st_oof + lam))
    )

    out = scored.groupBy("Rndrng_NPI", "Year").agg(
        F.count("*").alias("n_lines"),
        F.sum("line_pay").alias("tot_line_pay"),
        F.avg("res_chrg").alias("mean_res_chrg"),
        F.avg("res_pay").alias("mean_res_pay"),
        F.avg("res_spb").alias("mean_res_spb"),
        F.max("res_pay").alias("max_res_pay"),
        (F.sum(F.col("line_pay") * F.col("res_pay")) / F.greatest(F.sum("line_pay"), F.lit(1.0))).alias("wmean_res_pay"),
    )
    out_cnt, mean_chk = out.agg(F.count("*"), F.avg("mean_res_pay")).first()
    dt = time.perf_counter() - t_compute

    # Also read JVM child RSS via /proc if available
    rss_gb = get_peak_rss_gb()
    try:
        jvm_pid = spark.sparkContext._gateway.proc.pid
        with open(f"/proc/{jvm_pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    rss_gb += int(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except Exception:
        pass

    spark.stop()
    print(json.dumps({
        "engine": "PySpark",
        "rows_in": n_rows,
        "threads": threads,
        "rows_out": int(out_cnt),
        "elapsed_sec": round(dt, 3),
        "peak_rss_gb": round(rss_gb, 3),
        "mean_res_pay_chk": round(float(mean_chk), 6),
    }))


def build_combined_parquet():
    import duckdb
    combined = os.path.join(DATA_DIR, "CMS_PartB_Svc_2022_2023.parquet")
    if not os.path.exists(combined):
        con = duckdb.connect()
        con.execute(f"PRAGMA threads={min(os.cpu_count() or 8, 32)};")
        con.execute(f"""
            COPY (
                SELECT * FROM '{os.path.join(DATA_DIR, "CMS_PartB_Svc_2022.parquet")}'
                UNION ALL
                SELECT * FROM '{os.path.join(DATA_DIR, "CMS_PartB_Svc_2023.parquet")}'
            ) TO '{combined}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
    con = duckdb.connect()
    tot_rows = con.execute(f"SELECT COUNT(*) FROM '{combined}'").fetchone()[0]
    return combined, int(tot_rows)


def invoke_worker(engine: str, svc_path: str, n_rows: int, threads: int):
    cmd = [PYTHON_BIN, __file__, "--worker", engine, svc_path, str(n_rows), str(threads)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Last valid JSON line
    for line in reversed(res.stdout.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"No JSON output from {cmd}:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        engine, svc_path, n_rows, threads = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        if engine == "duckdb":
            run_duckdb_worker(svc_path, n_rows, threads)
        elif engine == "pandas":
            run_pandas_worker(svc_path, n_rows, threads)
        elif engine == "pyspark":
            run_pyspark_worker(svc_path, n_rows, threads)
        return

    svc_path, tot_rows = build_combined_parquet()
    print(f"[RQ1] Combined 2-year claim lines: {tot_rows:,} rows", flush=True)

    results = {"total_rows": tot_rows, "scale_scaling": [], "core_scaling": []}

    # (A) Data Scale Benchmark (fixed 16 cores for DuckDB & PySpark, 1 core for Pandas)
    scales = [2_000_000, 5_000_000, 10_000_000, tot_rows]
    for s in scales:
        n_arg = 0 if s == tot_rows else s
        for eng, th in [("pandas", 1), ("duckdb", 16), ("pyspark", 16)]:
            rec = invoke_worker(eng, svc_path, n_arg, th)
            rec["rows_in"] = s
            rec["throughput_k_rows_s"] = round(s / 1000.0 / max(rec["elapsed_sec"], 1e-6), 2)
            results["scale_scaling"].append(rec)
            print(f"  [SCALE {s:>10,}] {rec['engine']:8s} ({th:2d}c): {rec['elapsed_sec']:7.2f}s | "
                  f"{rec['throughput_k_rows_s']:8.1f}k rows/s | RSS {rec['peak_rss_gb']:.2f} GB | chk={rec['mean_res_pay_chk']}", flush=True)

    # (B) Core/Thread Parallel Scaling Benchmark on Full (~19M) dataset
    for eng in ["duckdb", "pyspark"]:
        t1 = None
        for th in [1, 4, 8, 16, 32]:
            rec = invoke_worker(eng, svc_path, 0, th)
            rec["rows_in"] = tot_rows
            if th == 1:
                t1 = rec["elapsed_sec"]
            rec["speedup"] = round(t1 / max(rec["elapsed_sec"], 1e-6), 2)
            rec["throughput_k_rows_s"] = round(tot_rows / 1000.0 / max(rec["elapsed_sec"], 1e-6), 2)
            results["core_scaling"].append(rec)
            print(f"  [CORES {th:>2d}] {rec['engine']:8s} (Full): {rec['elapsed_sec']:7.2f}s | "
                  f"Speedup {rec['speedup']:5.2f}x | RSS {rec['peak_rss_gb']:.2f} GB", flush=True)

    out_path = os.path.join(RESULTS_DIR, "rq1_etl_benchmark.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
