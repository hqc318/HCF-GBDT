"""
Step 6 (V2 Optimized): Publication-Grade Figure Generator (300-DPI PNG + PDF).
Upgrades over V1:
  - Unified A4-friendly typography and cleaner aspect ratios (no cramped labels when scaled down)
  - Fig 2(a): Intuitive dollar ticks ($1k - $10M) on log10 payment axis
  - Fig 3: Tighter 1x3 layout for larger readable fonts + de-overlapped RSS labels + ideal scaling reference
  - Fig 4: Decluttered to 5-6 key curves + Inset Zoom on low-FPR ROC audit region + fixed PR top clipping
  - Fig 5: Clean label spacing & improved contrast
  - Fig 6(a): Calibrated ROC-AUC y-axis range + explicit robustness annotation (eliminates visual dip illusion)
  - Fig 7(b): Replaced cramped stacked inset with crisp 4-row horizontal family bar chart acting as unified color legend
  - Fig 8(a): Horizontally aligned group headers & cleaner x-tick typography
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HCF_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RESULTS_DIR = os.environ.get("HCF_RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))
FIG_DIR = os.environ.get("HCF_FIG_DIR", os.path.join(PROJECT_ROOT, "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

for _fp in [
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
]:
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)

# Unified Nature/Science-inspired Academic Styling (A4-friendly sizing)
plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#4A5568"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["xtick.color"] = "#2D3748"
plt.rcParams["ytick.color"] = "#2D3748"
plt.rcParams["text.color"] = "#1F2933"
plt.rcParams["axes.labelcolor"] = "#1F2933"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = "#CBD5E0"
plt.rcParams["grid.alpha"] = 0.38
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.linewidth"] = 0.6
plt.rcParams["legend.framealpha"] = 0.95
plt.rcParams["legend.edgecolor"] = "#CBD5E0"
plt.rcParams["font.size"] = 10.5

# Cohesive Low-Saturation Palette (aligned with Fig 1 V3)
C = {
    "ours": "#B83B2A",       # Deep terracotta brick red (Hero HCF)
    "ours_dark": "#7F221A",  # Deep burgundy (RUS-HCF Champion)
    "ours_sec": "#D96B43",   # Warm burnt sienna (Secondary HCF)
    "steel": "#1E4E79",      # Academic steel blue (Primary baseline / Legitimate specialist)
    "steel_mid": "#4B82B0",  # Medium steel blue
    "steel_lt": "#94B3CE",   # Light steel blue
    "teal": "#1B7A68",       # Muted teal (Strong domain baseline / Case-Mix / Specialist release)
    "ochre": "#C48B28",      # Muted warm ochre (Macro-CF)
    "slate": "#64748B",      # Cool slate
    "gray": "#94A3B8",       # Subtle neutral gray (Secondary baselines)
    "gray_lt": "#CBD5E1",    # Very light gray (Weak baselines / Hatch fill)
    "ink": "#1F2933",        # Soft charcoal ink
}


def save_fig(fig, name: str):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=300, facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[FIG SAVED] {name}.png / .pdf", flush=True)


def smooth_density(values: np.ndarray, grid_edges: np.ndarray, sigma: float = 2.2):
    counts, edges = np.histogram(values, bins=grid_edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth = gaussian_filter1d(counts, sigma=sigma)
    return centers, smooth


def plot_fig2_data_distribution(master: pd.DataFrame, rq4: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # (a) Smooth KDE-like density curves with intuitive dollar tick labels
    ax = axes[0]
    pay_norm = np.log10(np.maximum(master.loc[master["y_full"] == 0, "Tot_Mdcr_Pymt_Amt"].to_numpy(), 1.0))
    pay_fraud = np.log10(np.maximum(master.loc[master["y_full"] == 1, "Tot_Mdcr_Pymt_Amt"].to_numpy(), 1.0))
    edges = np.linspace(2.0, 7.1, 160)
    xc, yn = smooth_density(pay_norm, edges, sigma=2.5)
    _, yf = smooth_density(pay_fraud, edges, sigma=3.5)

    ax.fill_between(xc, 0, yn, color=C["steel"], alpha=0.17, zorder=2)
    ax.plot(xc, yn, color=C["steel"], lw=2.3, zorder=3,
            label=f"正常/未除名医师 (n={len(pay_norm):,})")
    ax.fill_between(xc, 0, yf, color=C["ours"], alpha=0.17, zorder=2)
    ax.plot(xc, yf, color=C["ours"], lw=2.3, zorder=4,
            label=f"LEIE 欺诈正样本 (n={len(pay_fraud):,})")

    p95_n = np.percentile(pay_norm, 95)
    p95_f = np.percentile(pay_fraud, 95)
    ax.axvline(p95_n, color=C["steel"], ls="--", lw=1.45, alpha=0.9, zorder=4)
    ax.axvline(p95_f, color=C["ours"], ls="-.", lw=1.55, alpha=0.9, zorder=4)
    ax.annotate(f"正常 P95\n${10**p95_n/1e3:.1f}k", xy=(p95_n, 0.56), xytext=(p95_n - 0.14, 0.56),
                ha="right", va="center", fontsize=8.8, color=C["steel"], fontweight="bold")
    ax.annotate(f"欺诈 P95\n${10**p95_f/1e3:.1f}k", xy=(p95_f, 0.56), xytext=(p95_f + 0.14, 0.56),
                ha="left", va="center", fontsize=8.8, color=C["ours"], fontweight="bold")

    # Intuitive currency ticks instead of raw log10 integers
    ax.set_xticks([3, 4, 5, 6, 7])
    ax.set_xticklabels(["$1k", "$10k", "$100k", "$1M", "$10M"], fontsize=9.5)
    ax.set_xlabel("年度医保实际支付总额（对数刻度，USD）")
    ax.set_ylabel("概率密度")
    ax.set_title("(a) 年度医保支付长尾分布对比（主体重叠、右尾分化）", fontweight="bold", fontsize=10.8, pad=9)
    ax.set_xlim(2.2, 7.0)
    ax.set_ylim(0, 0.73)
    ax.legend(fontsize=8.8, frameon=True, loc="upper left")

    # (b) Top-10 specialties by confirmed fraud count & specialty fraud rate
    ax = axes[1]
    spec_cn = {
        "Family Practice": "家庭医学",
        "Internal Medicine": "内科",
        "Nurse Practitioner": "执业护师",
        "Chiropractic": "脊骨神经科",
        "Psychiatry": "精神科",
        "Certified Registered Nurse Anesthetist (CRNA)": "注册麻醉护师 (CRNA)",
        "Emergency Medicine": "急诊医学",
        "Podiatry": "足病科",
        "Licensed Clinical Social Worker": "临床社工 (LCSW)",
        "Obstetrics & Gynecology": "妇产科",
    }
    specs = rq4["distribution_stats"]["top10_fraud_specialties"]
    names = [spec_cn.get(s["Rndrng_Prvdr_Type"], s["Rndrng_Prvdr_Type"][:22]) for s in specs][::-1]
    cnts = [s["sum"] for s in specs][::-1]
    rates = [s["rate_pct"] for s in specs][::-1]
    y_pos = np.arange(len(names))
    bar_cols = [C["steel_lt"]] * 7 + [C["steel"]] * 3

    bars = ax.barh(y_pos, cnts, color=bar_cols, edgecolor="white", linewidth=0.6, height=0.66, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.3)
    ax.set_xlabel("已确认欺诈正样本数（医师-年）")
    ax.set_title("(b) 欺诈高发前 10 专科正样本量与专科发案率", fontweight="bold", fontsize=10.8, pad=9)
    ax.yaxis.grid(False)
    for idx, (b, c, r) in enumerate(zip(bars, cnts, rates)):
        ax.text(b.get_width() + 3.0, b.get_y() + b.get_height() / 2,
                f"{int(c)} ({r:.3f}%)", va="center", fontsize=8.8,
                fontweight="bold" if idx >= 7 else "normal",
                color=C["ink"])
    ax.set_xlim(0, max(cnts) * 1.36)

    plt.tight_layout(w_pad=2.4)
    save_fig(fig, "fig2_data_distribution")


def plot_fig3_etl_benchmark(rq1: dict):
    """1x3 Systems Benchmark: Tighter width for larger A4 fonts + de-overlapped labels."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.45))

    # (a) Runtime vs Data Scale
    ax = axes[0]
    df_s = pd.DataFrame(rq1["scale_scaling"])
    df_s["rows_m"] = df_s["rows_in"] / 1e6
    styles = [
        ("PySpark", C["steel"], "s", "-", "PySpark (16核)"),
        ("Pandas", C["slate"], "o", "--", "Pandas (单核)"),
        ("DuckDB", C["ours"], "^", "-", "DuckDB (16核)"),
    ]
    offsets = {
        ("Pandas", 2.0): (4, 8), ("Pandas", 5.0): (0, 8), ("Pandas", 10.0): (-12, 9), ("Pandas", 19.4): (-10, 8),
        ("PySpark", 2.0): (14, -14), ("PySpark", 5.0): (-4, 9), ("PySpark", 10.0): (-4, 9), ("PySpark", 19.4): (-8, -16),
        ("DuckDB", 2.0): (4, -15), ("DuckDB", 5.0): (0, -15), ("DuckDB", 10.0): (0, -15), ("DuckDB", 19.4): (-8, 9),
    }
    for eng, col, mk, ls, lbl in styles:
        sub = df_s[df_s["engine"] == eng].sort_values("rows_m")
        ax.plot(sub["rows_m"], sub["elapsed_sec"], color=col, marker=mk, ls=ls,
                lw=2.4 if eng == "DuckDB" else 1.9, ms=6.5, label=lbl, zorder=4 if eng == "DuckDB" else 3)
        for _, r in sub.iterrows():
            dx, dy = offsets.get((eng, round(r["rows_m"], 1)), (0, 8))
            ax.annotate(f"{r['elapsed_sec']:.1f}s", (r["rows_m"], r["elapsed_sec"]),
                        xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=8.6,
                        color=col, fontweight="bold" if eng == "DuckDB" else "normal")
    ax.annotate("limit() 触发\n单分区汇聚", xy=(10.2, 48.6), xytext=(12.6, 53.5),
                arrowprops=dict(arrowstyle="->", color=C["steel"], lw=1.0),
                fontsize=8.2, color=C["steel"])
    ax.set_xlabel("明细账单规模（百万行）")
    ax.set_ylabel("端到端 ETL 耗时（秒）")
    ax.set_title("(a) 数据规模扩展耗时对比", fontweight="bold", fontsize=10.8, pad=9)
    ax.set_ylim(-3.5, 62)
    ax.set_xlim(0.8, 21.8)
    ax.legend(frameon=True, loc="upper left", fontsize=8.5)

    # (b) Core Scaling Speedup on Full 19.42M Rows
    ax = axes[1]
    df_c = pd.DataFrame(rq1["core_scaling"])
    # Subtle Amdahl / Ideal reference slope in low-core regime
    ax.plot([1, 8], [1, 8], color=C["gray_lt"], ls=":", lw=1.3, label="理想线性加速参考", zorder=1)
    for eng, col, mk, y_offs in [
        ("DuckDB", C["ours"], "^", {1: (10, 10), 4: (8, -16), 8: (-4, 10), 16: (-2, 10), 32: (-18, 9)}),
        ("PySpark", C["steel"], "s", {1: (10, -14), 4: (-6, 10), 8: (10, -16), 16: (4, -17), 32: (-6, -22)}),
    ]:
        sub = df_c[df_c["engine"] == eng].sort_values("threads")
        ax.plot(sub["threads"], sub["speedup"], color=col, marker=mk,
                lw=2.4 if eng == "DuckDB" else 1.9, ms=6.5, label=f"{eng} 实际加速比", zorder=4 if eng == "DuckDB" else 3)
        for _, r in sub.iterrows():
            th = int(r["threads"])
            if th == 1:
                continue
            lbl_txt = f"{r['speedup']:.2f}× ({r['elapsed_sec']:.1f}s)" if th == 32 else f"{r['speedup']:.2f}×"
            ax.annotate(lbl_txt, (th, r["speedup"]), xytext=y_offs[th], textcoords="offset points",
                        ha="center", fontsize=8.6, color=col,
                        fontweight="bold" if (eng == "DuckDB" or th == 32) else "normal")
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.set_xlabel("并行 CPU 核数")
    ax.set_ylabel("相对单核实际加速比（Speedup）")
    ax.set_title("(b) 全量 19.42M 行多核并行加速比", fontweight="bold", fontsize=10.8, pad=9)
    ax.set_ylim(0.2, 8.8)
    ax.set_xlim(-1.2, 35.5)
    ax.legend(frameon=True, loc="upper left", fontsize=8.3)

    # (c) Peak Memory RSS on Full 19.42M Rows (de-overlapped annotations)
    ax = axes[2]
    pandas_rss = float(df_s[(df_s["engine"] == "Pandas") & (df_s["rows_in"] == 19416074)]["peak_rss_gb"].iloc[0])
    for eng, col, mk in [("PySpark", C["steel"], "s"), ("DuckDB", C["ours"], "^")]:
        sub = df_c[df_c["engine"] == eng].sort_values("threads")
        ax.plot(sub["threads"], sub["peak_rss_gb"], color=col, marker=mk,
                lw=2.4 if eng == "DuckDB" else 1.9, ms=6.5, label=f"{eng} 峰值内存", zorder=4 if eng == "DuckDB" else 3)
        for _, r in sub.iterrows():
            th = int(r["threads"])
            if th == 1:
                if eng == "DuckDB":
                    ax.annotate(f"{r['peak_rss_gb']:.1f} GB", (th, r["peak_rss_gb"]),
                                xytext=(-4, 14), textcoords="offset points", ha="center", fontsize=8.3,
                                color=col, fontweight="bold")
                else:
                    ax.annotate(f"{r['peak_rss_gb']:.1f} GB", (th, r["peak_rss_gb"]),
                                xytext=(6, -15), textcoords="offset points", ha="left", fontsize=8.3, color=col)
            elif th == 8:
                dy = 9 if eng == "PySpark" else -17
                ax.annotate(f"{r['peak_rss_gb']:.1f} GB", (th, r["peak_rss_gb"]),
                            xytext=(6 if eng == "DuckDB" else 0, dy), textcoords="offset points", ha="center", fontsize=8.5,
                            color=col, fontweight="bold" if eng == "DuckDB" else "normal")
            elif th == 32:
                dy = 9 if eng == "PySpark" else -17
                ax.annotate(f"{r['peak_rss_gb']:.1f} GB", (th, r["peak_rss_gb"]),
                            xytext=(-10, dy), textcoords="offset points", ha="center", fontsize=8.6,
                            color=col, fontweight="bold" if eng == "DuckDB" else "normal")
    ax.axhline(pandas_rss, color=C["slate"], ls="--", lw=1.4, label=f"Pandas 单核基准 ({pandas_rss:.2f} GB)")
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.set_xlabel("并行 CPU 核数")
    ax.set_ylabel("系统峰值常驻内存 RSS（GB）")
    ax.set_title("(c) 全量 19.42M 行峰值内存占用对比", fontweight="bold", fontsize=10.8, pad=9)
    ax.set_ylim(0, 28.0)
    ax.set_xlim(-2.6, 35.5)
    ax.legend(frameon=True, loc="upper left", fontsize=8.3)

    plt.tight_layout(w_pad=1.8)
    save_fig(fig, "fig3_etl_benchmark")


def plot_fig4_pr_roc_curves(preds_cv: pd.DataFrame, preds_oot: pd.DataFrame, rq2: dict):
    """
    2x2 Dual-Track PR & ROC Curves (Decluttered!):
      - Reduced from 8-9 overlapping curves to 5-6 representative curves
      - Added Inset Zoom on high-value low-FPR ROC region [0, 0.15]
      - Fixed PR curve top clipping in OOT panel + shaded practical audit band
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))

    # Disciplined 5-6 key curves per track (full table already reported in Table 2)
    cv_models = [
        ("IsolationForest", "Isolation Forest (无监督)", C["gray_lt"], ":", 1.4, 2),
        ("TabularResNet", "Tabular ResNet (深度表格)", C["gray"], "-.", 1.5, 2),
        ("RUS_LightGBM", "RUS-LightGBM (原始强基线)", C["steel"], "--", 1.9, 4),
        ("RUS_HCPCS_TFIDF_LGB", "RUS-HCPCS-TFIDF (编码基线)", C["teal"], "-.", 1.85, 4),
        ("HCF_XGBoost", "HCF-XGBoost (本文)", C["ours_sec"], "-", 2.35, 5),
        ("RUS_HCF_LightGBM", "RUS-HCF-LightGBM (本文)", C["ours_dark"], "-", 2.65, 6),
    ]
    oot_models = [
        ("IsolationForest", "Isolation Forest (无监督)", C["gray_lt"], ":", 1.4, 2),
        ("TabularResNet", "Tabular ResNet (深度表格)", C["gray"], "-.", 1.5, 2),
        ("RUS_CatBoost", "RUS-CatBoost (原始强基线)", C["steel"], "--", 1.9, 4),
        ("RUS_HCPCS_TFIDF_LGB", "RUS-HCPCS-TFIDF (编码基线)", C["teal"], "-.", 1.85, 4),
        ("RUS_HCF_XGBoost", "RUS-HCF-XGBoost (本文)", C["ours_sec"], "-", 2.35, 5),
        ("RUS_HCF_CatBoost", "RUS-HCF-CatBoost (本文)", C["ours_dark"], "-", 2.65, 6),
    ]

    configs = [
        (0, preds_cv, "y_full", rq2["track_a_cv"], cv_models, "实体分组五折交叉验证", 1.75, 0.50),
        (1, preds_oot, "y_oot_test", rq2["track_b_oot"], oot_models, "跨年度前瞻外推（2022→2023）", 1.25, 0.50),
    ]

    for row_idx, df_p, y_col, met_dict, mlist, tag, pr_ymax_pct, rec_xmax in configs:
        y = df_p[y_col].to_numpy()
        base_prev = float(y.mean())
        ax_pr = axes[row_idx, 0]
        ax_roc = axes[row_idx, 1]

        # Native inset_axes placed cleanly in open white space below main ROC curves & above legend
        axins = ax_roc.inset_axes([0.52, 0.39, 0.43, 0.32])
        axins.set_facecolor("#FAFBFD")

        max_pr_seen = 0.0
        for m, lbl, col, ls, lw, zord in mlist:
            pcol = f"prob_{m}"
            if pcol not in df_p.columns or m not in met_dict:
                continue
            probs = df_p[pcol].to_numpy()

            # PR curve
            prec, rec, _ = precision_recall_curve(y, probs)
            r_grid = np.linspace(0.018, rec_xmax, 150)
            p_interp = np.interp(r_grid, rec[::-1], prec[::-1]) * 100.0
            max_pr_seen = max(max_pr_seen, float(np.max(p_interp)))
            ax_pr.plot(r_grid, p_interp, color=col, ls=ls, lw=lw, zorder=zord,
                       label=f"{lbl} (AP={met_dict[m]['pr_auc']:.4f})")

            # ROC curve + inset
            fpr, tpr, _ = roc_curve(y, probs)
            f_grid = np.linspace(0.0, 1.0, 500)
            t_interp = np.interp(f_grid, fpr, tpr)
            ax_roc.plot(f_grid, t_interp, color=col, ls=ls, lw=lw, zorder=zord,
                        label=f"{lbl} (AUC={met_dict[m]['roc_auc']:.4f})")
            axins.plot(f_grid, t_interp, color=col, ls=ls, lw=lw * 0.9, zorder=zord)

        # Highlight practical Top-1% ~ Top-5% audit recall band in OOT PR panel
        if row_idx == 1:
            ax_pr.axvspan(0.08, 0.25, color=C["ours"], alpha=0.06, zorder=0)
            ax_pr.text(0.165, pr_ymax_pct * 0.34, "常用审计预算区间", ha="center",
                       fontsize=8.0, color=C["ours_dark"], fontweight="bold")

        ax_pr.axhline(base_prev * 100.0, color=C["gray"], ls=":", lw=1.1,
                      label=f"随机基线 ({base_prev*100:.3f}%)")
        ax_pr.set_xlabel("召回率 Recall（聚焦审计核心区 0–0.50）")
        ax_pr.set_ylabel("精确率 Precision (%)")
        ax_pr.set_title(f"({chr(97 + row_idx*2)}) {tag} — Precision-Recall 曲线", fontweight="bold", fontsize=10.8, pad=9)
        ax_pr.legend(fontsize=8.2, loc="upper right", frameon=True)
        ax_pr.set_xlim(0.0, rec_xmax)
        # Prevent top clipping while keeping visual scale disciplined
        y_top = max(pr_ymax_pct, min(max_pr_seen * 1.12, 1.85 if row_idx == 0 else 1.45))
        ax_pr.set_ylim(0.0, y_top)

        # Style ROC main panel
        ax_roc.plot([0, 1], [0, 1], color=C["gray_lt"], ls=":", lw=1.1)
        ax_roc.set_xlabel("假阳性率 FPR")
        ax_roc.set_ylabel("真阳性率 TPR")
        ax_roc.set_title(f"({chr(98 + row_idx*2)}) {tag} — ROC 曲线（含低误报区放大）", fontweight="bold", fontsize=10.8, pad=9)
        ax_roc.legend(fontsize=8.0, loc="lower right", frameon=True)
        ax_roc.set_xlim(0, 1.0)
        ax_roc.set_ylim(0, 1.02)

        # Style ROC Inset Zoom (Low-FPR high-value audit zone)
        axins.set_xlim(0.0, 0.15)
        axins.set_ylim(0.0, 0.62 if row_idx == 0 else 0.56)
        axins.set_xticks([0.0, 0.05, 0.10, 0.15])
        axins.set_yticks([0.0, 0.25, 0.50])
        axins.tick_params(labelsize=7.5)
        axins.set_title("低误报区放大 (FPR ≤ 0.15)", fontsize=7.8, fontweight="bold", pad=3, color=C["ink"])
        for sp in axins.spines.values():
            sp.set_visible(True)
            sp.set_color("#94A3B8")
            sp.set_linewidth(0.8)
        ax_roc.indicate_inset_zoom(axins, edgecolor="#94A3B8", alpha=0.8, lw=0.75, ls="--")

    plt.tight_layout(h_pad=2.3, w_pad=2.2)
    save_fig(fig, "fig4_pr_roc_curves")


def plot_fig5_ablation_imbalance(rq2: dict):
    """2x2 Vertically-Stacked Shared-X Panels (clean margins & A4-ready typography)."""
    fig = plt.figure(figsize=(13.2, 6.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 0.90], hspace=0.15, wspace=0.22)
    cv = rq2["track_a_cv"]

    # --- Left Column (a): Core Mechanism Ablation (XGBoost A0-A5) ---
    abl_xgb = [
        ("XGBoost", "A0: 原始\n+临床"),
        ("Abl_NaivePeer_XGB", "A1: +朴素\n州×专科均值"),
        ("Abl_MacroOnly_XGB", "A2: +仅宏观\n交叉拟合"),
        ("Abl_MicroOnly_XGB", "A3: +仅微观\n明细残差"),
        ("HCF_XGBoost", "A4: 完整\n双层 HCF"),
        ("Abl_InSampleCF_XGB", "A5: 无交叉拟合\n(折内泄漏)"),
    ]
    x_a = np.arange(len(abl_xgb))
    lbl_a = [item[1] for item in abl_xgb]
    pr_a = [cv[item[0]]["pr_auc"] * 1000.0 for item in abl_xgb]
    r1_a = [cv[item[0]]["recall_top_1p0pct"] * 100.0 for item in abl_xgb]

    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)

    bar_cols_a = [C["steel_lt"], C["steel_mid"], C["steel"], C["teal"], C["ours"], C["gray_lt"]]
    bars_a = ax_a1.bar(x_a, pr_a, width=0.52, color=bar_cols_a, edgecolor=C["ink"], linewidth=0.55, zorder=3)
    bars_a[-1].set_hatch("///")
    bars_a[-1].set_edgecolor(C["slate"])
    for i, (b, v) in enumerate(zip(bars_a, pr_a)):
        tag = f"{v:.2f}" + ("*" if i == 5 else "")
        ax_a1.text(b.get_x() + b.get_width() / 2, v + 0.12, tag, ha="center", va="bottom",
                   fontsize=8.8, fontweight="bold" if i == 4 else "normal",
                   color=C["ours"] if i == 4 else (C["slate"] if i == 5 else C["ink"]))
    ax_a1.set_ylabel(r"PR-AUC ($\times 10^{-3}$)")
    ax_a1.set_ylim(0, 5.1)
    ax_a1.set_title("(a) 核心机制逐层消融（固定标准 XGBoost 骨干）", fontweight="bold", fontsize=10.8, pad=9)
    ax_a1.xaxis.grid(False)
    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ax_a1.text(5, 4.72, "*折内泄漏虚高", ha="center", fontsize=8.0, color=C["slate"])

    ax_a2.plot(x_a[:5], r1_a[:5], color=C["steel"], lw=2.2, marker="o", ms=6.2, zorder=3)
    ax_a2.plot(x_a[4:], r1_a[4:], color=C["slate"], lw=1.6, ls="--", zorder=2)
    ax_a2.scatter([4], [r1_a[4]], color=C["ours"], s=76, zorder=5, edgecolor="white", linewidth=0.9)
    ax_a2.scatter([5], [r1_a[5]], color="white", edgecolor=C["slate"], s=60, linewidth=1.7, zorder=4)
    for i, v in enumerate(r1_a):
        dx = -8 if i == 2 else 0
        dy = 9 if i != 5 else -15
        ax_a2.annotate(f"{v:.2f}%", (i, v), xytext=(dx, dy), textcoords="offset points",
                       ha="center", fontsize=8.6,
                       fontweight="bold" if i == 4 else "normal",
                       color=C["ours"] if i == 4 else (C["slate"] if i == 5 else C["ink"]))
    ax_a2.set_ylabel("Recall@Top-1% (%)")
    ax_a2.set_ylim(13.2, 18.0)
    ax_a2.set_xticks(x_a)
    ax_a2.set_xticklabels(lbl_a, fontsize=8.7)
    ax_a2.xaxis.grid(False)

    # --- Right Column (b): Imbalance Strategy Comparison (HCF-LightGBM) ---
    imb_items = [
        ("Imb_FullWeight", "全比例加权\n(Full Weight)"),
        ("Imb_SqrtWeight", "平方根加权\n(√Weight)"),
        ("HCF_LightGBM", "标准正则化\nLogLoss"),
        ("Imb_FocalLoss", "焦点损失\n(Focal γ=2)"),
        ("Imb_RUS_Bag", "欠采样集成\n(RUS 1:30)"),
    ]
    x_b = np.arange(len(imb_items))
    lbl_b = [item[1] for item in imb_items]
    pr_b = [cv[item[0]]["pr_auc"] * 1000.0 for item in imb_items]
    roc_b = [cv[item[0]]["roc_auc"] for item in imb_items]

    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1], sharex=ax_b1)

    bar_cols_b = [C["gray_lt"], C["gray"], C["steel"], C["teal"], C["ours"]]
    bars_b = ax_b1.bar(x_b, pr_b, width=0.50, color=bar_cols_b, edgecolor=C["ink"], linewidth=0.55, zorder=3)
    for i, (b, v) in enumerate(zip(bars_b, pr_b)):
        ax_b1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom",
                   fontsize=8.8, fontweight="bold" if i == 4 else "normal",
                   color=C["ours"] if i == 4 else C["ink"])
    ax_b1.set_ylabel(r"PR-AUC ($\times 10^{-3}$)")
    ax_b1.set_ylim(0, 3.40)
    ax_b1.set_title("(b) 极端不平衡学习策略正交对比（固定 HCF-LightGBM）", fontweight="bold", fontsize=10.8, pad=9)
    ax_b1.xaxis.grid(False)
    plt.setp(ax_b1.get_xticklabels(), visible=False)

    ax_b2.plot(x_b, roc_b, color=C["teal"], lw=2.2, marker="o", ms=6.2, zorder=3)
    ax_b2.scatter([4], [roc_b[4]], color=C["ours"], s=76, zorder=5, edgecolor="white", linewidth=0.9)
    for i, v in enumerate(roc_b):
        ax_b2.annotate(f"{v:.3f}", (i, v), xytext=(0, 9), textcoords="offset points",
                       ha="center", fontsize=8.6,
                       fontweight="bold" if i == 4 else "normal",
                       color=C["ours"] if i == 4 else C["ink"])
    ax_b2.set_ylabel("ROC-AUC")
    ax_b2.set_ylim(0.46, 0.88)
    ax_b2.set_xticks(x_b)
    ax_b2.set_xticklabels(lbl_b, fontsize=8.7)
    ax_b2.xaxis.grid(False)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.12)
    save_fig(fig, "fig5_ablation_imbalance")


def plot_fig6_hyperparameter_sensitivity(rq2: dict):
    """Hyperparameter sensitivity with calibrated ROC-AUC scale to highlight stability cleanly."""
    fig = plt.figure(figsize=(13.0, 5.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 0.95], hspace=0.15, wspace=0.22)

    lam_df = pd.DataFrame(rq2["rq3_sensitivity"]["lambda_sweep"])
    k_df = pd.DataFrame(rq2["rq3_sensitivity"]["k_folds_sweep"])

    # --- Left Column (a): Empirical Bayes lambda sensitivity ---
    x_l = np.arange(len(lam_df))
    pr_l = lam_df["pr_auc"].to_numpy() * 1000.0
    roc_l = lam_df["roc_auc"].to_numpy()

    ax_l1 = fig.add_subplot(gs[0, 0])
    ax_l2 = fig.add_subplot(gs[1, 0], sharex=ax_l1)

    ax_l1.plot(x_l, pr_l, color=C["ours"], lw=2.3, marker="o", ms=6.8, zorder=3)
    ax_l1.axvspan(1.65, 2.35, color=C["ours"], alpha=0.08, zorder=1)
    ax_l1.scatter([2], [pr_l[2]], color=C["ours_dark"], s=84, zorder=5, edgecolor="white", linewidth=0.9)
    for i, v in enumerate(pr_l):
        ax_l1.annotate(f"{v:.2f}", (i, v), xytext=(0, 8), textcoords="offset points",
                       ha="center", fontsize=8.8, fontweight="bold" if i == 2 else "normal",
                       color=C["ours_dark"] if i == 2 else C["ink"])
    ax_l1.set_ylabel(r"PR-AUC ($\times 10^{-3}$)")
    ax_l1.set_ylim(2.55, 4.40)
    ax_l1.set_title("(a) 经验贝叶斯平滑系数 λ 敏感性（固定 K=5）", fontweight="bold", fontsize=10.8, pad=9)
    plt.setp(ax_l1.get_xticklabels(), visible=False)

    ax_l2.plot(x_l, roc_l, color=C["steel"], lw=2.2, marker="s", ms=6.2, zorder=3)
    ax_l2.axvspan(1.65, 2.35, color=C["ours"], alpha=0.08, zorder=1)
    for i, v in enumerate(roc_l):
        ax_l2.annotate(f"{v:.4f}", (i, v), xytext=(0, 8), textcoords="offset points",
                       ha="center", fontsize=8.4, color=C["steel"])
    roc_span = float(np.max(roc_l) - np.min(roc_l))
    ax_l2.text(0.50, 0.18, f"全区间极差仅 {roc_span:.4f}，对 λ 高度稳健",
               transform=ax_l2.transAxes, ha="center", va="center",
               fontsize=8.5, color=C["slate"],
               bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    ax_l2.set_ylabel("ROC-AUC")
    # Calibrated wider y-range prevents visual exaggeration of a 0.0011 ripple
    ax_l2.set_ylim(0.765, 0.802)
    ax_l2.set_xticks(x_l)
    ax_l2.set_xticklabels([f"λ = {int(v)}" for v in lam_df["lambda"]], fontsize=9.3)
    ax_l2.set_xlabel("经验贝叶斯收缩强度 λ（浅红区为默认推荐值 λ=20）")

    # --- Right Column (b): Cross-Fitting K-folds sensitivity ---
    x_k = np.arange(len(k_df))
    pr_k = k_df["pr_auc"].to_numpy() * 1000.0
    roc_k = k_df["roc_auc"].to_numpy()

    ax_k1 = fig.add_subplot(gs[0, 1])
    ax_k2 = fig.add_subplot(gs[1, 1], sharex=ax_k1)

    k_cols = [C["steel_lt"], C["ours"], C["teal"]]
    bars_k1 = ax_k1.bar(x_k, pr_k, width=0.44, color=k_cols, edgecolor=C["ink"], linewidth=0.55, zorder=3)
    for i, (b, v) in enumerate(zip(bars_k1, pr_k)):
        ax_k1.text(b.get_x() + b.get_width() / 2, v + 0.11, f"{v:.2f}", ha="center", va="bottom",
                   fontsize=8.8, fontweight="bold" if i == 1 else "normal",
                   color=C["ours"] if i == 1 else C["ink"])
    ax_k1.set_ylabel(r"PR-AUC ($\times 10^{-3}$)")
    ax_k1.set_ylim(0, 4.60)
    ax_k1.set_title("(b) 交叉拟合折数 K 敏感性（固定 λ=20）", fontweight="bold", fontsize=10.8, pad=9)
    ax_k1.xaxis.grid(False)
    plt.setp(ax_k1.get_xticklabels(), visible=False)

    ax_k2.plot(x_k, roc_k, color=C["steel"], lw=2.2, marker="s", ms=6.6, zorder=3)
    ax_k2.scatter([1], [roc_k[1]], color=C["ours"], s=82, zorder=5, edgecolor="white", linewidth=0.9)
    for i, v in enumerate(roc_k):
        ax_k2.annotate(f"{v:.4f}", (i, v), xytext=(0, 8), textcoords="offset points",
                       ha="center", fontsize=8.6, fontweight="bold" if i == 1 else "normal",
                       color=C["ours"] if i == 1 else C["steel"])
    ax_k2.set_ylabel("ROC-AUC")
    ax_k2.set_ylim(0.770, 0.805)
    ax_k2.set_xticks(x_k)
    ax_k2.set_xticklabels(["K = 3\n(计算成本 0.6×)", "K = 5（默认）\n(计算成本 1.0×)", "K = 10\n(计算成本 2.0×)"], fontsize=9.0)
    ax_k2.set_xlabel("实体分组交叉拟合折数 K")
    ax_k2.xaxis.grid(False)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.13)
    save_fig(fig, "fig6_hyperparameter_sensitivity")


def plot_fig7_capture_and_shap(rq4: dict):
    """
    1x2 Practical Audit Impact & Interpretability:
      - (a) Prospective OOT Dollar-Weighted Capture Curve
      - (b) TreeSHAP Top-15 + Crisp 4-Row Horizontal Family Breakdown Inset (replaces cramped stacked bar!)
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.0, 1.14]})

    # (a) Prospective OOT (2022->2023) Dollar-Weighted Fraud Capture Curve
    ax = axes[0]
    pcts = rq4["capture_curves"]["pcts"]
    oot_c = rq4["capture_curves"]["oot"]
    curve_specs = [
        ("RUS_HCF_CatBoost", "RUS-HCF-CatBoost (本文, Top1%=33.9%)", C["ours_dark"], "-", "o", 2.6, 6),
        ("RUS_HCF_XGBoost", "RUS-HCF-XGBoost (本文, Top1%=21.3%)", C["ours_sec"], "-.", "s", 2.0, 5),
        ("RUS_CatBoost", "RUS-CatBoost (原始, Top1%=23.8%)", C["steel"], "--", "^", 1.9, 4),
        ("RUS_HCPCS_TFIDF_LGB", "RUS-HCPCS-TFIDF (Top1%=13.2%)", C["teal"], ":", "D", 1.7, 4),
        ("XGBoost", "XGBoost (原始, Top1%=4.5%)", C["slate"], "--", "v", 1.3, 3),
        ("LightGBM", "LightGBM (原始, Top1%=2.9%)", C["gray"], ":", "x", 1.3, 3),
    ]
    for m, lbl, col, ls, mk, lw, zord in curve_specs:
        if m in oot_c:
            vals = [v * 100.0 for v in oot_c[m]["dollar_capture"]]
            ax.plot(pcts, vals, color=col, ls=ls, marker=mk, lw=lw, ms=5.4 if lw >= 1.8 else 4.4,
                    label=lbl, zorder=zord)

    ax.plot([0, 20], [0, 20], color=C["gray_lt"], ls=":", lw=1.2, label="随机稽查基线")
    ax.axvline(1.0, color=C["ink"], ls="--", lw=1.05, alpha=0.55)
    ax.text(1.5, 81.5, "Top-1% 审计预算线\nHCF 33.9% vs 原始 23.8%",
            va="center", ha="left", fontsize=8.5, color=C["ours_dark"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", fc="#FDF3F2", ec=C["ours"], lw=0.8))

    ax.set_xlabel("人工稽查覆盖比例 Top-K% (%)")
    ax.set_ylabel("捕获未来新增欺诈涉案金额比例 (%)")
    ax.set_title("(a) 跨年前瞻外推（2022→2023）涉案资金捕获曲线", fontweight="bold", fontsize=10.8, pad=9)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    ax.set_xlim(0, 20.5)
    ax.set_ylim(0, 91)

    # (b) Global TreeSHAP Top-15 Feature Importance + Clean 4-Row Family Breakdown Inset
    ax = axes[1]
    imp = rq4["shap_and_cases"]["top20_importance"][:15][::-1]
    feat_cn = {
        "Rndrng_Prvdr_Type": "医疗专科类别",
        "Rndrng_Prvdr_State_Abrvtn": "执业所在州",
        "Bene_CC_PH_Arthritis_V2_Pct": "关节炎慢病患者占比",
        "chrg_to_alowd_ratio": "总申报/核准溢价倍率",
        "Bene_CC_PH_Cancer6_V2_Pct": "肿瘤慢病患者占比",
        "fac_line_share": "住院/机构场所账单占比",
        "bene_65_74_share": "65–74 岁患者占比",
        "Bene_CC_PH_Osteoporosis_V2_Pct": "骨质疏松患者占比",
        "Bene_CC_BH_Alz_NonAlzdem_V2_Pct": "认知障碍患者占比",
        "Bene_CC_PH_CKD_V2_Pct": "慢性肾病患者占比",
        "micro_r_spb_std": "微观人均刷单残差标准差",
        "bene_lt65_share": "65 岁以下残障患者占比",
        "micro_r_pay_std": "微观单次支付残差标准差",
        "micro_r_markup_mean": "微观均值溢价率残差",
        "Bene_CC_BH_Anxiety_V1_Pct": "焦虑症患者占比",
    }
    grp_colors = {
        "Micro-CF": C["ours"],
        "Macro-CF": C["ochre"],
        "Case-Mix": C["teal"],
        "Raw-Billing": C["steel"],
    }
    names = [feat_cn.get(d["feature"], d["feature"]) for d in imp]
    vals = [d["mean_abs_shap"] for d in imp]
    cols = [grp_colors.get(d["group"], C["gray"]) for d in imp]

    y_pos = np.arange(len(names))
    bars_s = ax.barh(y_pos, vals, color=cols, height=0.66, edgecolor="white", linewidth=0.5, zorder=3)
    for b, v, d in zip(bars_s, vals, imp):
        is_cf = d["group"] in ("Micro-CF", "Macro-CF")
        ax.text(v + 0.007, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center",
                fontsize=8.3, fontweight="bold" if is_cf else "normal",
                color=C["ours"] if is_cf else C["ink"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.0)
    ax.set_xlabel("全局平均绝对 SHAP 贡献值 mean(|SHAP|)")
    ax.yaxis.grid(False)
    gs_share = rq4["shap_and_cases"]["group_shap_share_pct"]
    cf_tot = gs_share.get("Micro-CF", 0) + gs_share.get("Macro-CF", 0)
    ax.set_title(f"(b) 全局精确 TreeSHAP 归因前 15 特征（反事实残差总占比 {cf_tot:.1f}%）",
                 fontweight="bold", fontsize=10.6, pad=9)
    ax.set_xlim(0, max(vals) * 1.25)

    # Crisp 4-row horizontal bar chart inset (serves BOTH as family share breakdown & color legend!)
    ins = ax.inset_axes([0.45, 0.08, 0.52, 0.34])
    ins.set_facecolor("#FAFBFD")
    fams = [
        ("宏观反事实", gs_share.get("Macro-CF", 6.72), C["ochre"]),
        ("微观反事实", gs_share.get("Micro-CF", 23.54), C["ours"]),
        ("原始计费/身份", gs_share.get("Raw-Billing", 33.61), C["steel"]),
        ("患者临床复杂度", gs_share.get("Case-Mix", 36.13), C["teal"]),
    ]
    fy = np.arange(len(fams))
    f_vals = [f[1] for f in fams]
    f_cols = [f[2] for f in fams]
    f_lbls = [f[0] for f in fams]

    ins.barh(fy, f_vals, color=f_cols, height=0.58, edgecolor="white", linewidth=0.6, zorder=3)
    for y_i, v_i, c_i in zip(fy, f_vals, f_cols):
        ins.text(v_i + 1.2, y_i, f"{v_i:.1f}%", va="center", ha="left",
                 fontsize=8.2, fontweight="bold", color=c_i)
    ins.set_yticks(fy)
    ins.set_yticklabels(f_lbls, fontsize=8.1, color=C["ink"])
    ins.set_xlim(0, 50)
    ins.set_xticks([])
    ins.grid(False)
    ins.tick_params(axis="y", length=0, pad=4)
    for sp_name, sp in ins.spines.items():
        sp.set_visible(True)
        sp.set_color("#CBD5E0")
        sp.set_linewidth(0.8)
    ins.set_title("四大特征族颜色图例与 SHAP 总占比", fontsize=8.4, fontweight="bold", pad=5, color=C["ink"])

    plt.tight_layout(w_pad=2.3)
    save_fig(fig, "fig7_capture_and_shap")


def plot_fig8_case_study(rq4: dict):
    """1x2 Concrete Case Studies with horizontally aligned group headers & cleaner ticks."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.08, 1.0]})

    spec_short = {
        "Family Practice": "家庭医学",
        "Clinical Laboratory": "临床实验室",
        "Interventional Radiology": "介入放射科",
        "Vascular Surgery": "血管外科",
        "Ophthalmology": "眼科",
    }

    frauds = rq4["shap_and_cases"]["caught_fraud_cases"][:3]
    specs = rq4["shap_and_cases"]["protected_specialist_cases"][:3]
    cases = []
    for i, c in enumerate(frauds):
        sp = spec_short.get(c["Rndrng_Prvdr_Type"], c["Rndrng_Prvdr_Type"][:10])
        excl = c.get("excl_type", "")
        lbl_x = f"欺诈{i+1} ({excl})\n{sp}·{c['Rndrng_Prvdr_State_Abrvtn']}\n{int(c['Tot_Benes'])}人 | HCC {c['Bene_Avg_Risk_Scre']:.2f}"
        lbl_y = f"欺诈{i+1} · {sp} ({c['Rndrng_Prvdr_State_Abrvtn']})"
        cases.append((lbl_x, lbl_y, c["Tot_Mdcr_Pymt_Amt"] / 1e5, c["macro_exp_pay_dollars"] / 1e5,
                      c["rank_pct_raw"], c["rank_pct_hcf"], "fraud"))
    for i, c in enumerate(specs):
        sp = spec_short.get(c["Rndrng_Prvdr_Type"], c["Rndrng_Prvdr_Type"][:10])
        lbl_x = f"合规{i+1} (未除名)\n{sp}·{c['Rndrng_Prvdr_State_Abrvtn']}\n{int(c['Tot_Benes']):,}人 | HCC {c['Bene_Avg_Risk_Scre']:.2f}"
        lbl_y = f"合规{i+1} · {sp} ({c['Rndrng_Prvdr_State_Abrvtn']})"
        cases.append((lbl_x, lbl_y, c["Tot_Mdcr_Pymt_Amt"] / 1e5, c["macro_exp_pay_dollars"] / 1e5,
                      c["rank_pct_raw"], c["rank_pct_hcf"], "normal"))

    # (a) Actual vs Counterfactual Expected Payment
    ax = axes[0]
    x = np.arange(len(cases))
    w = 0.36
    act = [c[2] for c in cases]
    exp = [c[3] for c in cases]

    ax.axvspan(-0.55, 2.5, color="#FDF3F2", alpha=0.72, zorder=0)
    ax.axvspan(2.5, 5.55, color="#F2F6FA", alpha=0.72, zorder=0)
    ax.axvline(2.5, color=C["slate"], ls="--", lw=1.1, zorder=2)

    b_act = ax.bar(x - w / 2, act, w,
                   color=[C["ours"] if c[6] == "fraud" else C["steel"] for c in cases],
                   edgecolor="white", linewidth=0.6, zorder=3, label="实际年度医保支付额")
    b_exp = ax.bar(x + w / 2, exp, w, color="#DCE3EA", hatch="///",
                   edgecolor=C["slate"], linewidth=0.6, zorder=3, label="反事实正常预期支付额")

    for ba, be, c in zip(b_act, b_exp, cases):
        ax.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 0.25,
                f"${ba.get_height()*100:.0f}k", ha="center", va="bottom", fontsize=8.0,
                fontweight="bold", color=C["ours"] if c[6] == "fraud" else C["steel"])
        ax.text(be.get_x() + be.get_width() / 2, be.get_height() + 0.25,
                f"${be.get_height()*100:.0f}k", ha="center", va="bottom", fontsize=7.8, color=C["slate"])

    # Horizontally aligned group headers at y=16.7
    ax.text(1.0, 13.6, "已核实欺诈案例\n实际支付为正常预期 2.3×–11.4×",
            ha="center", va="center", fontsize=8.6, color=C["ours"], fontweight="bold")
    ax.text(4.0, 16.9, "高业务量合规专家\n高额由病情与规模合理解释",
            ha="center", va="center", fontsize=8.6, color=C["steel"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cases], fontsize=8.0)
    ax.set_ylabel("年度医保支付金额（十万美元）")
    ax.set_title("(a) 实际支付与反事实正常预期对比（含条款、病人数与 HCC 分）", fontweight="bold", fontsize=10.4, pad=9)
    ax.legend(fontsize=8.3, frameon=True, loc="upper left")
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(0, 18.8)
    ax.xaxis.grid(False)

    # (b) Log-Scale Risk Percentile Shift
    ax = axes[1]
    ax.set_xscale("log")
    ax.axvspan(0.08, 1.0, color="#FDF3F2", alpha=0.68, zorder=0)
    ax.axvline(1.0, color=C["ours"], ls="--", lw=1.4, zorder=2, label="Top-1% 审计预算线")

    y_pos = np.arange(len(cases))[::-1]
    for yp, c in zip(y_pos, cases):
        rp, hp, kind = c[4], c[5], c[6]
        col = C["ours"] if kind == "fraud" else C["teal"]
        ax.annotate("", xy=(hp, yp), xytext=(rp, yp),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.34",
                                    color=col, lw=2.3, shrinkA=4, shrinkB=4), zorder=4)
        ax.scatter(rp, yp, color=C["gray"], s=60, zorder=5, edgecolors=C["ink"], linewidths=0.55)
        ax.scatter(hp, yp, color=col, s=82, zorder=6, edgecolors="white", linewidths=0.75)
        if kind == "fraud":
            ax.text(rp * 1.22, yp, f"{rp:.2f}% → {hp:.2f}%", va="center", ha="left",
                    fontsize=8.6, color=col, fontweight="bold")
        else:
            ax.text(hp * 1.18, yp, f"{rp:.2f}% → {hp:.2f}%", va="center", ha="left",
                    fontsize=8.6, color=col, fontweight="bold")

    ax.text(0.32, 5.58, "优先稽查区\n(Top-1% 以内)", ha="center", va="top",
            fontsize=8.2, color=C["ours"], fontweight="bold")
    ax.scatter([], [], color=C["gray"], s=58, edgecolors=C["ink"], linewidths=0.5, label="原始 XGBoost 排名")
    ax.scatter([], [], color=C["ours"], s=74, label="HCF（欺诈拉入 Top-0.4%）")
    ax.scatter([], [], color=C["teal"], s=74, label="HCF（合规专家移至 Top-19%+）")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[1] for c in cases], fontsize=8.8)
    ax.set_xlim(0.11, 150.0)
    ax.set_ylim(-0.6, 5.88)
    ax.set_xticks([0.2, 0.5, 1, 3, 10, 30])
    ax.set_xticklabels(["0.2%", "0.5%", "1%", "3%", "10%", "30%"], fontsize=9.0)
    ax.set_xlabel("全美风险排名百分位 Top-%（对数坐标，越小越优先稽查）")
    ax.set_title("(b) 风险排名百分位迁移：捕获隐蔽欺诈与释放合规专家", fontweight="bold", fontsize=10.4, pad=9)
    ax.legend(fontsize=7.9, loc="upper right", frameon=True)
    ax.yaxis.grid(False)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig8_case_studies")


def main():
    with open(os.path.join(RESULTS_DIR, "rq1_etl_benchmark.json")) as f:
        rq1 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "rq2_rq3_results.json")) as f:
        rq2 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "rq4_audit_shap.json")) as f:
        rq4 = json.load(f)

    master = pd.read_parquet(os.path.join(DATA_DIR, "features_master.parquet"), columns=["y_full", "Tot_Mdcr_Pymt_Amt"])
    preds_cv = pd.read_parquet(os.path.join(RESULTS_DIR, "predictions_cv.parquet"))
    preds_oot = pd.read_parquet(os.path.join(RESULTS_DIR, "predictions_oot.parquet"))

    plot_fig2_data_distribution(master, rq4)
    plot_fig3_etl_benchmark(rq1)
    plot_fig4_pr_roc_curves(preds_cv, preds_oot, rq2)
    plot_fig5_ablation_imbalance(rq2)
    plot_fig6_hyperparameter_sensitivity(rq2)
    plot_fig7_capture_and_shap(rq4)
    plot_fig8_case_study(rq4)
    print("[ALL 7 EXPERIMENTAL FIGURES REGENERATED - V2]", flush=True)


if __name__ == "__main__":
    main()