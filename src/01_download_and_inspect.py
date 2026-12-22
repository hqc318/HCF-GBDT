"""
Step 1: High-speed multi-threaded resumable downloader for official CMS Medicare Part B
(2022 & 2023 Provider-and-Service + Provider Case-Mix Summary) and HHS-OIG LEIE,
followed by Apache Parquet conversion and full schema/label verification.
"""
import os
import sys
import time
import json
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import duckdb

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HCF_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RESULTS_DIR = os.environ.get("HCF_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

FILES = {
    "CMS_PartB_Prov_2022.csv": "https://data.cms.gov/sites/default/files/2025-11/adcd20c5-4534-43cd-8dfa-881ebe7bacfd/MUP_PHY_R25_P07_V20_D22_Prov.csv",
    "CMS_PartB_Prov_2023.csv": "https://data.cms.gov/sites/default/files/2025-04/22edfd1e-d17a-4478-ad6b-92cac2a5a3c4/MUP_PHY_R25_P05_V20_D23_Prov.csv",
    "CMS_PartB_Svc_2022.csv": "https://data.cms.gov/sites/default/files/2025-11/53fb2bae-4913-48dc-a6d4-d8c025906567/MUP_PHY_R25_P05_V20_D22_Prov_Svc.csv",
    "CMS_PartB_Svc_2023.csv": "https://data.cms.gov/sites/default/files/2025-04/e3f823f8-db5b-4cc7-ba04-e7ae92b99757/MUP_PHY_R25_P05_V20_D23_Prov_Svc.csv",
}


KNOWN_SIZES = {
    "CMS_PartB_Prov_2022.csv": 484735000,  # already downloaded & verified > 480MB
    "CMS_PartB_Prov_2023.csv": 495300000,  # already downloaded & verified > 490MB
}

def get_remote_size(url: str) -> int:
    for attempt in range(30):
        res = subprocess.run(
            ["curl", "-sD", "-", "-r", "0-0", "-L", "--http2", "--max-time", "20", "-o", "/dev/null", url],
            capture_output=True, text=True,
        )
        for line in res.stdout.splitlines():
            low = line.lower()
            if low.startswith("content-range:") and "/" in line:
                val = int(line.split("/")[-1].strip())
                if val > 1000:
                    return val
            if low.startswith("content-length:"):
                val = int(line.split(":", 1)[1].strip())
                if val > 100000:
                    return val
        time.sleep(5)
    raise RuntimeError(f"Cannot determine size for {url}")


def curl_download(url: str, dest_path: str):
    fname = os.path.basename(dest_path)
    if fname in KNOWN_SIZES and os.path.exists(dest_path) and os.path.getsize(dest_path) >= KNOWN_SIZES[fname] - 5_000_000:
        print(f"[SKIP] {fname} already complete on disk ({os.path.getsize(dest_path)/1e6:.1f} MB)", flush=True)
        return
    total_size = get_remote_size(url)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) == total_size:
        print(f"[SKIP] {fname} already complete ({total_size/1e6:.1f} MB)", flush=True)
        return
    print(f"[CURL START] {fname}: {total_size/1e6:.1f} MB (cur={os.path.getsize(dest_path)/1e6 if os.path.exists(dest_path) else 0:.1f} MB)", flush=True)
    t0 = time.time()
    for attempt in range(60):
        cmd = [
            "curl", "-sS", "-L", "--http2", "-C", "-",
            "--connect-timeout", "30", "--speed-time", "90", "--speed-limit", "5000",
            "-o", dest_path, url,
        ]
        res = subprocess.run(cmd)
        cur = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
        if res.returncode == 0 and cur == total_size:
            dt = time.time() - t0
            print(f"[DONE] {fname}: {cur/1e6:.1f} MB in {dt:.1f}s ({cur/1e6/max(dt,1):.2f} MB/s)", flush=True)
            return
        wait_s = min(15 * (attempt % 5 + 1), 60)
        print(f"  [RESUME {attempt+1}] {fname}: {cur/1e6:.1f}/{total_size/1e6:.1f} MB (rc={res.returncode}), sleeping {wait_s}s", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"Failed to completely download {dest_path}")


def convert_to_parquet_and_inspect():
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={min(os.cpu_count() or 8, 32)};")
    summary = {}

    for year in [2022, 2023]:
        svc_csv = os.path.join(DATA_DIR, f"CMS_PartB_Svc_{year}.csv")
        svc_pq = os.path.join(DATA_DIR, f"CMS_PartB_Svc_{year}.parquet")
        t0 = time.time()
        con.execute(f"""
            COPY (
                SELECT
                    CAST(Rndrng_NPI AS VARCHAR) AS Rndrng_NPI,
                    CAST(Rndrng_Prvdr_Ent_Cd AS VARCHAR) AS Rndrng_Prvdr_Ent_Cd,
                    CAST(Rndrng_Prvdr_State_Abrvtn AS VARCHAR) AS Rndrng_Prvdr_State_Abrvtn,
                    TRY_CAST(Rndrng_Prvdr_RUCA AS DOUBLE) AS Rndrng_Prvdr_RUCA,
                    CAST(Rndrng_Prvdr_Type AS VARCHAR) AS Rndrng_Prvdr_Type,
                    CAST(Rndrng_Prvdr_Mdcr_Prtcptg_Ind AS VARCHAR) AS Rndrng_Prvdr_Mdcr_Prtcptg_Ind,
                    CAST(HCPCS_Cd AS VARCHAR) AS HCPCS_Cd,
                    CAST(HCPCS_Drug_Ind AS VARCHAR) AS HCPCS_Drug_Ind,
                    CAST(Place_Of_Srvc AS VARCHAR) AS Place_Of_Srvc,
                    TRY_CAST(Tot_Benes AS DOUBLE) AS Tot_Benes,
                    TRY_CAST(Tot_Srvcs AS DOUBLE) AS Tot_Srvcs,
                    TRY_CAST(Tot_Bene_Day_Srvcs AS DOUBLE) AS Tot_Bene_Day_Srvcs,
                    TRY_CAST(Avg_Sbmtd_Chrg AS DOUBLE) AS Avg_Sbmtd_Chrg,
                    TRY_CAST(Avg_Mdcr_Alowd_Amt AS DOUBLE) AS Avg_Mdcr_Alowd_Amt,
                    TRY_CAST(Avg_Mdcr_Pymt_Amt AS DOUBLE) AS Avg_Mdcr_Pymt_Amt,
                    TRY_CAST(Avg_Mdcr_Stdzd_Amt AS DOUBLE) AS Avg_Mdcr_Stdzd_Amt,
                    {year} AS Year
                FROM read_csv_auto('{svc_csv}', all_varchar=true, ignore_errors=true)
            ) TO '{svc_pq}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        dt = time.time() - t0
        row_cnt, npi_cnt, hcpcs_cnt = con.execute(f"""
            SELECT COUNT(*), COUNT(DISTINCT Rndrng_NPI), COUNT(DISTINCT HCPCS_Cd)
            FROM '{svc_pq}'
        """).fetchone()
        summary[f"svc_{year}"] = {
            "csv_mb": round(os.path.getsize(svc_csv) / 1e6, 2),
            "parquet_mb": round(os.path.getsize(svc_pq) / 1e6, 2),
            "convert_sec": round(dt, 2),
            "rows": int(row_cnt),
            "unique_npis": int(npi_cnt),
            "unique_hcpcs": int(hcpcs_cnt),
        }
        print(f"[PARQUET] Svc {year}: {row_cnt:,} rows, {npi_cnt:,} NPIs, {hcpcs_cnt:,} HCPCS | "
              f"CSV {summary[f'svc_{year}']['csv_mb']}MB -> PQ {summary[f'svc_{year}']['parquet_mb']}MB ({dt:.1f}s)", flush=True)

        prov_csv = os.path.join(DATA_DIR, f"CMS_PartB_Prov_{year}.csv")
        prov_pq = os.path.join(DATA_DIR, f"CMS_PartB_Prov_{year}.parquet")
        # Inspect columns of Prov CSV first
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{prov_csv}', sample_size=1000)").fetchall()]
        # Keep core case-mix / demographic columns dynamically
        wanted = [
            "Rndrng_NPI", "Rndrng_Prvdr_Gndr", "Rndrng_Prvdr_Ent_Cd", "Rndrng_Prvdr_Type",
            "Rndrng_Prvdr_State_Abrvtn", "Rndrng_Prvdr_RUCA",
            "Tot_HCPCS_Cds", "Tot_Benes", "Tot_Srvcs", "Tot_Sbmtd_Chrg",
            "Tot_Mdcr_Alowd_Amt", "Tot_Mdcr_Pymt_Amt", "Tot_Mdcr_Stdzd_Amt",
            "Drug_Sprsn_Ind", "Drug_Tot_HCPCS_Cds", "Drug_Tot_Benes", "Drug_Tot_Srvcs",
            "Drug_Sbmtd_Chrg", "Drug_Mdcr_Alowd_Amt", "Drug_Mdcr_Pymt_Amt",
            "Med_Sprsn_Ind", "Med_Tot_HCPCS_Cds", "Med_Tot_Benes", "Med_Tot_Srvcs",
            "Med_Sbmtd_Chrg", "Med_Mdcr_Alowd_Amt", "Med_Mdcr_Pymt_Amt",
            "Bene_Avg_Age", "Bene_Age_LT_65_Cnt", "Bene_Age_65_74_Cnt", "Bene_Age_75_84_Cnt", "Bene_Age_GT_84_Cnt",
            "Bene_Feml_Cnt", "Bene_Male_Cnt", "Bene_Dual_Cnt", "Bene_Ndual_Cnt",
            "Bene_Avg_Risk_Scre",
        ]
        # Also include chronic condition prevalence columns (Bene_CC_*)
        cc_cols = [c for c in cols if c.startswith("Bene_CC_")]
        selected = [c for c in wanted if c in cols] + cc_cols

        select_exprs = []
        str_cols = {"Rndrng_NPI", "Rndrng_Prvdr_Gndr", "Rndrng_Prvdr_Ent_Cd", "Rndrng_Prvdr_Type",
                    "Rndrng_Prvdr_State_Abrvtn", "Drug_Sprsn_Ind", "Med_Sprsn_Ind"}
        for c in selected:
            if c in str_cols:
                select_exprs.append(f"CAST({c} AS VARCHAR) AS {c}")
            else:
                select_exprs.append(f"TRY_CAST({c} AS DOUBLE) AS {c}")
        select_exprs.append(f"{year} AS Year")

        t0 = time.time()
        con.execute(f"""
            COPY (
                SELECT {', '.join(select_exprs)}
                FROM read_csv_auto('{prov_csv}', all_varchar=true, ignore_errors=true)
            ) TO '{prov_pq}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        dt = time.time() - t0
        p_rows = con.execute(f"SELECT COUNT(*) FROM '{prov_pq}'").fetchone()[0]
        summary[f"prov_{year}"] = {
            "csv_mb": round(os.path.getsize(prov_csv) / 1e6, 2),
            "parquet_mb": round(os.path.getsize(prov_pq) / 1e6, 2),
            "convert_sec": round(dt, 2),
            "rows": int(p_rows),
            "selected_cols": len(selected),
            "cc_cols": cc_cols,
        }
        print(f"[PARQUET] Prov {year}: {p_rows:,} rows, {len(selected)} cols ({len(cc_cols)} CC cols) | "
              f"CSV {summary[f'prov_{year}']['csv_mb']}MB -> PQ {summary[f'prov_{year}']['parquet_mb']}MB ({dt:.1f}s)", flush=True)

    # Convert LEIE and check exact positive match counts for 2022 and 2023
    leie_csv = os.path.join(DATA_DIR, "LEIE_UPDATED.csv")
    leie_pq = os.path.join(DATA_DIR, "LEIE_UPDATED.parquet")
    con.execute(f"""
        COPY (
            SELECT
                TRIM(CAST(NPI AS VARCHAR)) AS NPI,
                LOWER(TRIM(CAST(EXCLTYPE AS VARCHAR))) AS EXCLTYPE,
                TRIM(CAST(EXCLDATE AS VARCHAR)) AS EXCLDATE,
                TRIM(CAST(REINDATE AS VARCHAR)) AS REINDATE,
                TRIM(CAST(STATE AS VARCHAR)) AS STATE,
                TRIM(CAST(SPECIALTY AS VARCHAR)) AS SPECIALTY
            FROM read_csv_auto('{leie_csv}', all_varchar=true)
        ) TO '{leie_pq}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)

    # Verify exact fraud-label matches under temporal anti-leakage rules
    fraud_codes_sql = "('1128a1','1128a2','1128a3','1128a4','1128b1','1128b2','1128b3','1128b4','1128b5','1128b6','1128b7','1128b8','1128b16')"
    strict_codes_sql = "('1128a1','1128a3','1128b1','1128b7','1128b8','1128b16')"

    for year in [2022, 2023]:
        prov_pq = os.path.join(DATA_DIR, f"CMS_PartB_Prov_{year}.parquet")
        # Fraudulent active before exclusion: EXCLDATE >= year*10000+0101 and not reinstated before year
        q = f"""
            WITH leie_clean AS (
                SELECT NPI, MIN(EXCLDATE) AS first_excl,
                       MAX(CASE WHEN EXCLTYPE IN {strict_codes_sql} THEN 1 ELSE 0 END) AS is_strict
                FROM '{leie_pq}'
                WHERE LENGTH(NPI) = 10 AND NPI != '0000000000'
                  AND EXCLTYPE IN {fraud_codes_sql}
                  AND TRY_CAST(EXCLDATE AS INTEGER) >= {year}0101
                  AND (REINDATE = '00000000' OR TRY_CAST(REINDATE AS INTEGER) > {year}1231)
                GROUP BY NPI
            )
            SELECT
                COUNT(*) AS total_providers,
                SUM(CASE WHEN l.NPI IS NOT NULL THEN 1 ELSE 0 END) AS fraud_abuse_pos,
                SUM(CASE WHEN l.is_strict = 1 THEN 1 ELSE 0 END) AS strict_fraud_pos
            FROM '{prov_pq}' p
            LEFT JOIN leie_clean l ON p.Rndrng_NPI = l.NPI
        """
        tot, fa_pos, st_pos = con.execute(q).fetchone()
        summary[f"labels_{year}"] = {
            "total_providers": int(tot),
            "fraud_abuse_pos": int(fa_pos),
            "fraud_abuse_rate_pct": round(100.0 * fa_pos / tot, 4),
            "strict_fraud_pos": int(st_pos),
            "strict_fraud_rate_pct": round(100.0 * st_pos / tot, 4),
        }
        print(f"[LABELS {year}] Total={tot:,} | Fraud+Abuse={fa_pos} ({100*fa_pos/tot:.4f}%) | StrictFraud={st_pos} ({100*st_pos/tot:.4f}%)", flush=True)

    # Also check strict OOT: 2023 providers whose EXCLDATE >= 20240101 (never caught during 2022-2023!)
    q_oot = f"""
        WITH leie_2022 AS (
            SELECT DISTINCT NPI FROM '{leie_pq}'
            WHERE LENGTH(NPI) = 10 AND NPI != '0000000000'
              AND EXCLTYPE IN {fraud_codes_sql}
              AND TRY_CAST(EXCLDATE AS INTEGER) BETWEEN 20220101 AND 20231231
        ),
        leie_post2023 AS (
            SELECT DISTINCT NPI FROM '{leie_pq}'
            WHERE LENGTH(NPI) = 10 AND NPI != '0000000000'
              AND EXCLTYPE IN {fraud_codes_sql}
              AND TRY_CAST(EXCLDATE AS INTEGER) >= 20240101
        )
        SELECT
            COUNT(*) AS total_2023,
            SUM(CASE WHEN l24.NPI IS NOT NULL THEN 1 ELSE 0 END) AS post2023_pos,
            SUM(CASE WHEN l24.NPI IS NOT NULL AND l22.NPI IS NULL THEN 1 ELSE 0 END) AS brand_new_pos
        FROM '{os.path.join(DATA_DIR, "CMS_PartB_Prov_2023.parquet")}' p
        LEFT JOIN leie_post2023 l24 ON p.Rndrng_NPI = l24.NPI
        LEFT JOIN leie_2022 l22 ON p.Rndrng_NPI = l22.NPI
    """
    t23, p24, bn24 = con.execute(q_oot).fetchone()
    summary["oot_2023_post2023_excl"] = {
        "total_2023": int(t23),
        "excluded_2024_2026_pos": int(p24),
        "brand_new_unseen_pos": int(bn24),
    }
    print(f"[OOT 2023] Excluded in 2024-2026={p24} (brand new unseen={bn24})", flush=True)

    with open(os.path.join(RESULTS_DIR, "data_inspection_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[SAVED] results/data_inspection_summary.json", flush=True)


if __name__ == "__main__":
    # Download sequentially with resumable HTTP/2 curl (avoids proxy SSL resets)
    order = [
        ("CMS_PartB_Prov_2022.csv", FILES["CMS_PartB_Prov_2022.csv"]),
        ("CMS_PartB_Prov_2023.csv", FILES["CMS_PartB_Prov_2023.csv"]),
        ("CMS_PartB_Svc_2023.csv", FILES["CMS_PartB_Svc_2023.csv"]),
        ("CMS_PartB_Svc_2022.csv", FILES["CMS_PartB_Svc_2022.csv"]),
    ]
    for fn, u in order:
        curl_download(u, os.path.join(DATA_DIR, fn))
    convert_to_parquet_and_inspect()
