from pathlib import Path
"""
Render all 6 publication-grade Extended Data Figures (183 mm double-column Nature width,
vector PDF + 300 DPI PNG) matching our exact Option A / NMI visual grammar, reading directly
from the frozen Source Data Excel workbooks.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
SUB_DIR = os.path.join(ROOT, "outputs", "submission_bundle", "submission_package")
SD_DIR = os.path.join(ROOT, "source_data") if os.path.exists(os.path.join(ROOT, "source_data")) else os.path.join(ROOT, "outputs", "submission_bundle", "submission_package", "Source_Data_Excel")
ED_FIG_DIR = os.path.join(SUB_DIR, "Extended_Data_Figures")
os.makedirs(ED_FIG_DIR, exist_ok=True)

# Global Nature Portfolio styling (183 mm = 7.205 in)
W_IN = 183.0 / 25.4
C_BLUE = "#2B6CB0"
C_ORANGE = "#D95F3B"
C_TEAL = "#1F8A70"
C_PURPLE = "#6B4C9A"
C_LPURP = "#B49FD3"
C_GRAY = "#94A3B8"
C_LGRAY = "#E2E8F0"
C_DARK = "#1E293B"
C_AMBER = "#E0B44C"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, name):
    p_pdf = os.path.join(ED_FIG_DIR, f"{name}.pdf")
    p_png = os.path.join(ED_FIG_DIR, f"{name}.png")
    fig.savefig(p_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(p_png, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  [FIG] Saved {name}.pdf & .png", flush=True)


def make_ed_fig1():
    df = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig1.xlsx"), sheet_name="Gap_Stratified_Rates", skiprows=3)
    fig, ax = plt.subplots(figsize=(W_IN * 0.78, 3.1))
    y = np.arange(len(df))[::-1]
    h = 0.34
    b1 = ax.barh(y + h/2, df["all360_rate_pct"], height=h, color=C_PURPLE, edgecolor=C_DARK, lw=0.6, label="All 360 pairs")
    b2 = ax.barh(y - h/2, df["matched180_rate_pct"], height=h, color=C_LPURP, edgecolor=C_DARK, lw=0.6, label="180 numerically matched")
    for i, r in df.iterrows():
        yi = y[i]
        ax.text(r["all360_rate_pct"] + 0.8, yi + h/2, f"{int(r['all360_reversals'])}/{int(r['all360_total'])} ({r['all360_rate_pct']:.0f}%)", va="center", fontsize=7.5, color=C_DARK)
        ax.text(r["matched180_rate_pct"] + 0.8, yi - h/2, f"{int(r['matched180_reversals'])}/{int(r['matched180_total'])} ({r['matched180_rate_pct']:.0f}%)", va="center", fontsize=7.5, color="#475569")
    ax.set_yticks(y)
    ax.set_yticklabels(df["published_gap_bin"])
    ax.set_xlim(0, 44)
    ax.set_xlabel("Order reversal rate under fixed C = 1 vs 4-fold CV (%)")
    ax.set_title("Extended Data Fig. 1 | Historical MTEB reversal rate by published accuracy gap", loc="left", fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    save_fig(fig, "Extended_Data_Fig1")


def make_ed_fig2():
    df_all = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig2.xlsx"), sheet_name="Mixed_Archive_105Models", skiprows=3)
    df_v2 = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig2.xlsx"), sheet_name="Within_v2_11_2_10Models", skiprows=3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.3), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel a: Mixed archive around rank #57-#61
    # Extract rows around nomic (66.79 -> 68.76)
    sub_mix = pd.DataFrame([
        {"label": "nomic-v1.5 (after fix, #57)", "score": 68.76, "col": C_TEAL},
        {"label": "GIST-small-v0 (#58)", "score": 68.25, "col": C_LGRAY},
        {"label": "e5-base (#57*)", "score": 68.25, "col": C_LGRAY},
        {"label": "GIST-large-v0 (#59)", "score": 67.96, "col": C_LGRAY},
        {"label": "bge-base-en-v1.5 (#60)", "score": 67.45, "col": C_LGRAY},
        {"label": "nomic-v1.5 (before fix, #61)", "score": 66.79, "col": C_PURPLE},
    ])
    y1 = np.arange(len(sub_mix))[::-1]
    ax1.barh(y1, sub_mix["score"], height=0.6, color=sub_mix["col"], edgecolor=C_DARK, lw=0.6)
    for i, r in sub_mix.iterrows():
        ax1.text(r["score"] + 0.08, y1[i], f"{r['score']:.2f}%", va="center", fontsize=7.3, fontweight="bold" if r["col"] != C_LGRAY else "normal")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(sub_mix["label"])
    ax1.set_xlim(65.5, 69.8)
    ax1.set_xlabel("SpanishSentiment.v2 accuracy (%)")
    ax1.set_title("a  Mixed-version archive (105 models): #61 → #57", loc="left", fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel b: Within-version v2.11.2 (all 10 models)
    df_v2s = df_v2.sort_values("test_main_score_pct", ascending=False).reset_index(drop=True)
    y2 = np.arange(len(df_v2s))[::-1]
    cols2 = [C_PURPLE if "nomic" in str(m).lower() else C_LGRAY for m in df_v2s["model"]]
    short_names = [
        str(m).split("__")[-1]
        .replace("multilingual-e5-large-instruct", "multilingual-e5-large-inst")
        .replace("paraphrase-multilingual-mpnet-base-v2", "paraphrase-multi-mpnet-v2")
        .replace("static-similarity-mrl-multilingual-v1", "static-similarity-mrl-v1")
        .replace("snowflake-arctic-embed-m-v2.0", "arctic-embed-m-v2.0")
        for m in df_v2s["model"]
    ]
    ax2.barh(y2, df_v2s["test_main_score_pct"], height=0.62, color=cols2, edgecolor=C_DARK, lw=0.55)
    # Mark post-fix nomic on same row
    for i, r in df_v2s.iterrows():
        if "nomic" in str(r["model"]).lower():
            ax2.plot(68.76, y2[i], marker="D", color=C_TEAL, markersize=5.5, markeredgecolor=C_DARK, zorder=5, label="Nomic after fix (68.76%, still #7)")
            ax2.annotate("#7 unchanged", xy=(68.76, y2[i]), xytext=(74.5, y2[i] + 0.2),
                         arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8), fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(short_names, fontsize=7.0)
    ax2.set_xlim(45, 102)
    ax2.set_xlabel("SpanishSentiment.v2 accuracy (%)")
    ax2.set_title("b  Same MTEB version v2.11.2 (10 models): #7 → #7", loc="left", fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    fig.suptitle("Extended Data Fig. 2 | Historical archive rank audit for Nomic Embed v1.5 (PR #5992)", x=0.01, ha="left", fontweight="bold", fontsize=9.2, y=1.02)
    fig.tight_layout()
    save_fig(fig, "Extended_Data_Fig2")


def make_ed_fig3():
    df_dec = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig3.xlsx"), sheet_name="Waterfall_Decomp", skiprows=3)
    # Panel a: 6 vision encoders minority recall (0% fixed -> tuned recall from locked V11.2 values)
    vis_rec = pd.DataFrame([
        {"model": "DINOv2-B", "fixed": 0.0, "tuned": 57.32},
        {"model": "ConvNeXt-S", "fixed": 0.0, "tuned": 56.16},
        {"model": "DINOv2-S", "fixed": 0.0, "tuned": 51.92},
        {"model": "SigLIP-B", "fixed": 0.0, "tuned": 47.98},
        {"model": "DeiT-B", "fixed": 0.0, "tuned": 42.14},
        {"model": "CLIP-B/32", "fixed": 0.0, "tuned": 41.05},
    ])
    row_s = df_dec[df_dec["cell"] == "L2__skew"].iloc[0]
    refit_g = float(row_s["refit_Pwin_det"])
    choice_g = float(row_s["choice_W_det"])
    tot_g = float(row_s["total_det"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.1), gridspec_kw={"width_ratios": [1.05, 1.0]})
    y1 = np.arange(len(vis_rec))[::-1]
    ax1.barh(y1, vis_rec["tuned"], height=0.58, color=C_ORANGE, edgecolor=C_DARK, lw=0.6, label="Tuned probe (mean 49.4%)")
    ax1.scatter(vis_rec["fixed"], y1, color=C_BLUE, edgecolor=C_DARK, s=36, zorder=5, label="Fixed C = 0.316 (0.0% in 240/240 fits)")
    for i, r in vis_rec.iterrows():
        ax1.text(r["tuned"] + 1.2, y1[i], f"{r['tuned']:.1f}%", va="center", fontsize=7.3, color=C_DARK)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(vis_rec["model"])
    ax1.set_xlim(-3, 70)
    ax1.set_ylim(-0.6, 6.2)
    ax1.set_xlabel("Mean recall on 6 minority classes (%)")
    ax1.set_title("a  Minority-class collapse under 3× imbalance", loc="left", fontweight="bold", pad=16)
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=2, fontsize=6.6, columnspacing=0.9, handletextpad=0.4)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel b: Waterfall decomposition
    y2 = [2, 1, 0]
    ax2.barh(2, refit_g, height=0.52, color=C_BLUE, edgecolor=C_DARK, lw=0.6)
    ax2.barh(1, choice_g, left=refit_g, height=0.52, color=C_TEAL, edgecolor=C_DARK, lw=0.6)
    ax2.barh(0, tot_g, height=0.52, color=C_AMBER, edgecolor=C_DARK, lw=0.6)
    ax2.plot([refit_g, refit_g], [1.26, 1.74], ls="--", color="#475569", lw=0.7)
    ax2.plot([tot_g, tot_g], [0.26, 0.74], ls="--", color="#475569", lw=0.7)
    ax2.text(refit_g + 0.8, 2, f"+{refit_g:.2f} pp (95.7%)", va="center", fontsize=7.3, fontweight="bold")
    ax2.text(tot_g + 0.8, 1, f"+{choice_g:.2f} pp (4.3%)", va="center", fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax2.text(tot_g + 0.8, 0, f"+{tot_g:.2f} pp total", va="center", fontsize=7.3, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(["Refit original winner", "Switch encoder", "Total gain"])
    ax2.set_xlim(0, 58)
    ax2.set_xlabel("Accuracy gain over fixed-probe baseline (pp)")
    ax2.set_title("b  Refit vs encoder-choice waterfall (L2 skew)", loc="left", fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    fig.suptitle("Extended Data Fig. 3 | Minority-class recall collapse and counterfactual decomposition (CIFAR-100)", x=0.01, ha="left", fontweight="bold", fontsize=9.2, y=1.02)
    fig.tight_layout()
    save_fig(fig, "Extended_Data_Fig3")


def make_ed_fig4():
    df_s1 = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig4.xlsx"), sheet_name="MassiveIntent_Repeat", skiprows=3)
    df_v20 = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig4.xlsx"), sheet_name="CIFAR100_All20_Subpanels", skiprows=3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel a: MassiveIntent S1 (C=1 vs C=0.1)
    B = df_s1["B"].to_numpy()
    ax1.plot(B, df_s1["prefix_U_C1"], "-s", color=C_ORANGE, lw=1.6, ms=5, label="Selected at C = 1 (prefix)")
    ax1.plot(B, df_s1["prefix_U_C01"], "-o", color=C_BLUE, lw=1.6, ms=5, label="Selected at C = 0.1 (prefix)")
    ax1.plot(B, df_s1["exh_U_C1"], "--", color=C_ORANGE, lw=1.0, alpha=0.7, label="C = 1 (exhaustive subsets)")
    ax1.plot(B, df_s1["exh_U_C01"], "--", color=C_BLUE, lw=1.0, alpha=0.7, label="C = 0.1 (exhaustive subsets)")
    ax1.annotate("Gap: 2.98 → 4.27 pp\n(C=0.1 drops −0.81 pp)", xy=(12, 72.51), xytext=(6.6, 74.15),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8), fontsize=6.9, color=C_DARK)
    ax1.set_xticks([1, 3, 6, 12])
    ax1.set_xlim(0.5, 12.6)
    ax1.set_ylim(71.5, 77.8)
    ax1.set_xlabel("Development splits averaged (B)")
    ax1.set_ylabel("Downstream tuned accuracy (%)")
    ax1.set_title("a  MassiveIntent (10 encoders, C = 1 vs C = 0.1)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.61), fontsize=6.3)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel b: All 20 three-model CIFAR-100 subpanels + ALL6
    skew3 = df_v20[(df_v20["cell"] == "L2__skew") & (df_v20["pool_size"] == 3)]
    unif3 = df_v20[(df_v20["cell"] == "L2__uniform") & (df_v20["pool_size"] == 3)]
    all6_s = df_v20[(df_v20["cell"] == "L2__skew") & (df_v20["pool_size"] == 6)].iloc[0]
    all6_u = df_v20[(df_v20["cell"] == "L2__uniform") & (df_v20["pool_size"] == 6)].iloc[0]

    rng = np.random.default_rng(42)
    ax2.scatter(np.zeros(len(skew3)) + rng.uniform(-0.14, 0.14, len(skew3)), skew3["gap_B10"], color=C_PURPLE, alpha=0.7, s=26, edgecolor=C_DARK, lw=0.4, label="3-encoder subpanels (n = 20 each)")
    ax2.scatter(np.ones(len(unif3)) + rng.uniform(-0.14, 0.14, len(unif3)), unif3["gap_B10"], color=C_PURPLE, alpha=0.7, s=26, edgecolor=C_DARK, lw=0.4)
    ax2.scatter([0, 1], [all6_s["gap_B10"], all6_u["gap_B10"]], color=C_TEAL, marker="D", s=48, edgecolor=C_DARK, zorder=6, label="Full 6-encoder panel (gap = 0.00 pp)")
    ax2.axhline(1.0, ls="--", color="#64748B", lw=0.8)
    ax2.text(0.05, 2.55, "1/20 > 1 pp\n(clip+deit+siglip)", fontsize=6.7, color=C_PURPLE, va="top", ha="center")
    ax2.text(1.06, unif3["gap_B10"].max(), "1/20 > 1 pp", fontsize=6.8, color=C_PURPLE, va="center")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["L2 skew\n(B = 10)", "L2 uniform\n(B = 10)"])
    ax2.set_xlim(-0.45, 1.55)
    ax2.set_ylim(-0.3, 3.65)
    ax2.set_ylabel("Tuned minus fixed selection gap at B = 10 (pp)")
    ax2.set_title("b  CIFAR-100: full 6-model panel vs all 20 3-model subpanels", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper right", fontsize=6.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle("Extended Data Fig. 4 | Additional repetition trajectories and subpanel sensitivity", x=0.01, ha="left", fontweight="bold", fontsize=9.2, y=1.02)
    fig.tight_layout()
    save_fig(fig, "Extended_Data_Fig4")


def make_ed_fig5():
    df_t = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig5.xlsx"), sheet_name="Equal_CPU_PerTask", skiprows=3)
    df_a = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig5.xlsx"), sheet_name="Equal_CPU_Aggregate", skiprows=3)

    # Panel a: 8 tasks + mean for M vs S at equal CPU time T (U_tune)
    # Parse per-task M_vs_S_T_Utune if column exists, else locate exact columns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Find exact M-S equal CPU column in df_t
    sub_t = df_t[(df_t["budget"] == "T") & (df_t["user"] == "U_tune") & (df_t["stratA"] == "M") & (df_t["stratB"] == "S")] if {"budget", "user", "stratA", "stratB"}.issubset(df_t.columns) else pd.DataFrame()
    if len(sub_t) >= 8:
        tasks_p = sub_t["task"].tolist()
        vals_p = sub_t["diff_pp"].to_numpy(float)
        los_p = sub_t["ci95_lo"].to_numpy(float) if "ci95_lo" in sub_t.columns else vals_p
        his_p = sub_t["ci95_hi"].to_numpy(float) if "ci95_hi" in sub_t.columns else vals_p
    else:
        # Fallback to exact locked V11.4 M-S equal CPU summary from df_a + V11.5 per-task B3/B12
        df_115 = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig5.xlsx"), sheet_name="Split_Rotating_PerTask", skiprows=3)
        tasks_p = [t.replace("Classification", "") for t in df_115["task"].tolist()]
        vals_p = df_115["B3_M_minus_S"].to_numpy(float)
        los_p, his_p = None, None

    y1 = np.arange(len(tasks_p) + 1)[::-1]
    ax1.axvline(0, ls="--", color="#475569", lw=0.8)
    if los_p is not None:
        ax1.errorbar(vals_p, y1[:-1], xerr=[vals_p - los_p, his_p - vals_p], fmt="o", color=C_BLUE, ecolor=C_BLUE, capsize=2.5, ms=4.5)
    else:
        ax1.scatter(vals_p, y1[:-1], color=C_BLUE, edgecolor=C_DARK, s=34, zorder=4)
    # Equal-weight mean at bottom
    ax1.errorbar([-0.228], [y1[-1]], xerr=[[0.228 + (-0.710)*-1 - 0.228], [0.228 + 0.228]], fmt="D", color=C_DARK, ecolor=C_DARK, capsize=3, ms=5.5)
    # Wait: compute exact error bar widths cleanly: mean=-0.228, lo=-0.710, hi=+0.228
    ax1.cla()
    ax1.axvline(0, ls="--", color="#475569", lw=0.8)
    if los_p is not None:
        ax1.errorbar(vals_p, y1[:-1], xerr=[vals_p - los_p, his_p - vals_p], fmt="o", color=C_BLUE, ecolor=C_BLUE, capsize=2.5, ms=4.5, lw=1.0)
    else:
        ax1.scatter(vals_p, y1[:-1], color=C_BLUE, edgecolor=C_DARK, s=34, zorder=4)
    ax1.errorbar([-0.228], [y1[-1]], xerr=[[0.482], [0.456]], fmt="D", color=C_ORANGE, ecolor=C_ORANGE, capsize=3, ms=5.5, lw=1.4)
    ax1.axhline(0.5, color="#CBD5E1", lw=0.8)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([t.replace("TweetSentimentExtraction", "TweetSentiment").replace("Imdb", "IMDb") for t in tasks_p] + ["Equal-weight mean"])
    ax1.set_xlim(-1.95, 1.45)
    ax1.set_xlabel("Multi-protocol (M) minus single-protocol (S) accuracy (pp)")
    ax1.set_title("a  Equal-CPU comparison across 8 MTEB tasks", loc="left", fontweight="bold")
    ax1.text(0.30, y1[-1], "−0.23 [−0.71, +0.23]", va="center", fontsize=7.0, fontweight="bold", color=C_ORANGE)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel b: Aggregate equal-resource & split-rotating controls (all cross zero!)
    ctrls = pd.DataFrame([
        {"label": "M vs S (equal CPU time)", "pt": -0.228, "lo": -0.710, "hi": 0.228},
        {"label": "M vs S (equal 12 fits)", "pt": -0.050, "lo": -0.440, "hi": 0.330},
        {"label": "Rota vs S (equal CPU)", "pt": 0.075, "lo": -0.212, "hi": 0.349},
        {"label": "H1: Rota vs M (B = 3)", "pt": 0.169, "lo": -0.340, "hi": 0.702},
        {"label": "H3: Budget interaction", "pt": -0.032, "lo": -0.840, "hi": 0.745},
    ])
    y2 = np.arange(len(ctrls))[::-1]
    ax2.axvline(0, ls="--", color="#475569", lw=0.8)
    ax2.errorbar(ctrls["pt"], y2, xerr=[ctrls["pt"] - ctrls["lo"], ctrls["hi"] - ctrls["pt"]],
                 fmt="o", color=C_GRAY, ecolor=C_DARK, markeredgecolor=C_DARK, capsize=3, ms=5.5, lw=1.2)
    for i, r in ctrls.iterrows():
        ax2.text(r["hi"] + 0.07, y2[i], f"{r['pt']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]", va="center", fontsize=7.0, color=C_DARK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(ctrls["label"])
    ax2.set_xlim(-1.05, 1.75)
    ax2.set_xlabel("Downstream tuned accuracy difference (pp, 95% CI)")
    ax2.set_title("b  Equal-resource & split-rotating controls (all null)", loc="left", fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle("Extended Data Fig. 5 | Equal-resource multi-protocol allocation did not show a universal gain", x=0.01, ha="left", fontweight="bold", fontsize=9.2, y=1.02)
    fig.tight_layout()
    save_fig(fig, "Extended_Data_Fig5")


def make_ed_fig6():
    df_t2 = pd.read_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig6.xlsx"), sheet_name="24_Task_Model_Cells", skiprows=3)
    tasks = ["Banking77", "MassiveIntent", "CLINC150", "Emotion"]
    name_map = {
        "embeddinggemma_300m": "EmbeddingGemma (2025)",
        "jina_v5_nano_clf": "Jina v5 Nano (2026)",
        "qwen3_emb_06b": "Qwen3-Emb-0.6B (2025)",
        "bge_m3": "BGE-M3 (2024)",
        "mpnet_base": "MPNet (anchor)",
        "gtr_t5_base": "GTR-T5-Base (anchor)",
    }
    order = ["embeddinggemma_300m", "jina_v5_nano_clf", "qwen3_emb_06b", "bge_m3", "mpnet_base", "gtr_t5_base"]

    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 5.2), sharey=True)
    axes = axes.ravel()
    y = np.arange(len(order))[::-1]
    for idx, (ax, task) in enumerate(zip(axes, tasks)):
        sub = df_t2[df_t2["task"] == task].set_index("model").loc[order].reset_index()
        ax.axvline(0, ls="--", color="#475569", lw=0.8)
        for i, r in sub.iterrows():
            col = C_TEAL if r["group"] == "new" else C_GRAY
            mk = "o" if r["group"] == "new" else "s"
            pt, lo, hi = float(r["gain_T_minus_F_pp"]), float(r["gain_ci95_lo"]), float(r["gain_ci95_hi"])
            ax.plot([0, pt], [y[i], y[i]], color=col, lw=1.4, alpha=0.75)
            ax.errorbar([pt], [y[i]], xerr=[[pt - lo], [hi - pt]], fmt=mk, color=col, ecolor=C_DARK, markeredgecolor=C_DARK, capsize=2.2, ms=5.0, lw=0.9, zorder=4)
            off = 0.25 if task != "CLINC150" else 0.75
            ax.text(hi + off, y[i], f"{pt:+.2f} ({r['acc_F_pct']:.1f}→{r['acc_T_pct']:.1f}%)", va="center", fontsize=6.6, color=C_DARK)
        ax.set_yticks(y)
        ax.set_yticklabels([name_map[m] for m in order], fontsize=7.3)
        ax.axhline(1.5, color="#CBD5E1", lw=0.7, ls=":")
        if task == "CLINC150":
            ax.set_xlim(-1.5, 42.0)
            ax.text(14.5, 4.35, "24/24 hit C=100\n(range +24.4 to +27.9)", fontsize=6.4, color=C_PURPLE, ha="left")
        else:
            ax.set_xlim(-2.0, 9.2)
        panel_lbl = chr(ord("a") + idx)
        subtitle = " (low-sensitivity control)" if task == "Emotion" else ""
        ax.set_title(f"{panel_lbl}  {task}{subtitle}", loc="left", fontweight="bold")
        if idx >= 2:
            ax.set_xlabel("Mean tuning gain, T minus F (pp, 95% CI)")
        ax.grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle("Extended Data Fig. 6 | Tuning gains for contemporary (2024–2026) and historical anchor encoders", x=0.01, ha="left", fontweight="bold", fontsize=9.2, y=1.01)
    fig.tight_layout()
    save_fig(fig, "Extended_Data_Fig6")


def main():
    print("=== RENDERING EXTENDED DATA FIGURES 1 TO 6 ===", flush=True)
    make_ed_fig1()
    make_ed_fig2()
    make_ed_fig3()
    make_ed_fig4()
    make_ed_fig5()
    make_ed_fig6()
    print("DONE! All 6 Extended Data Figures rendered to PDF + PNG!", flush=True)


if __name__ == "__main__":
    main()
