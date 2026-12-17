from pathlib import Path
"""
Build all 12 Nature Portfolio Source Data Excel workbooks (Source_Data_Fig1..6.xlsx and
Source_Data_Extended_Data_Fig1..6.xlsx) PLUS Extended_Data_Tables.xlsx.
Every plotted number lives DIRECTLY inside cleanly styled Excel sheets (zero folder pointers!).
"""
import os
import json
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
KIT_SRC = os.path.join(ROOT, "outputs", "v11_6", "NMI_Figures_Web_Handoff_Kit", "source")
FA_DIR = os.environ.get("FINAL_AUDIT_DIR", str(Path(__file__).resolve().parents[2] / "source_data"))
SUB_DIR = os.path.join(ROOT, "outputs", "submission_bundle", "submission_package")
SD_DIR = os.path.join(SUB_DIR, "Source_Data_Excel")
os.makedirs(SD_DIR, exist_ok=True)

HEADER_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Arial", size=10, color="111827")
TITLE_FONT = Font(name="Arial", size=11, bold=True, color="1F4E79")
NOTE_FONT = Font(name="Arial", size=9, italic=True, color="4B5563")
THIN_BORDER = Border(
    bottom=Side(style="thin", color="D1D5DB"),
    top=Side(style="thin", color="D1D5DB"),
)


def write_excel(path, sheets):
    """sheets: list of (sheet_name, title_line, note_line, DataFrame)"""
    wb = Workbook()
    wb.remove(wb.active)
    for sname, title, note, df in sheets:
        ws = wb.create_sheet(title=sname[:31])
        ws.views.sheetView[0].showGridLines = True
        row_cur = 1
        if title:
            ws.cell(row=row_cur, column=1, value=title).font = TITLE_FONT
            row_cur += 1
        if note:
            ws.cell(row=row_cur, column=1, value=note).font = NOTE_FONT
            row_cur += 1
        if title or note:
            row_cur += 1

        # Header row
        for c_idx, col in enumerate(df.columns, 1):
            cell = ws.cell(row=row_cur, column=c_idx, value=str(col))
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.freeze_panes = ws.cell(row=row_cur + 1, column=1)
        row_cur += 1

        # Body rows
        for _, r in df.iterrows():
            for c_idx, val in enumerate(r.tolist(), 1):
                if isinstance(val, (np.floating, float)) and np.isnan(val):
                    val = ""
                elif isinstance(val, (np.integer,)):
                    val = int(val)
                elif isinstance(val, (np.floating,)):
                    val = float(val)
                elif isinstance(val, (np.bool_,)):
                    val = bool(val)
                elif isinstance(val, (list, dict, tuple)):
                    val = str(val)
                cell = ws.cell(row=row_cur, column=c_idx, value=val)
                cell.font = BODY_FONT
                cell.border = THIN_BORDER
            row_cur += 1

        # Auto-fit column widths (bounded)
        for c_idx, col in enumerate(df.columns, 1):
            vals = [str(col)] + [str(x) for x in df[col].head(100).tolist()]
            w = min(max(len(v) for v in vals) + 3, 42)
            ws.column_dimensions[get_column_letter(c_idx)].width = max(w, 10)

    wb.save(path)
    print(f"  [XLSX] {os.path.basename(path):42s} ({len(sheets)} tabs, {os.path.getsize(path)/1024:.1f} KB)")


def build_all_source_data():
    print("=== BUILDING 12 NATURE PORTFOLIO SOURCE DATA EXCEL WORKBOOKS ===", flush=True)
    df_420 = pd.read_csv(os.path.join(KIT_SRC, "complete_420.csv"))
    df_enc = pd.read_csv(os.path.join(KIT_SRC, "encoders.csv"))
    df_360 = pd.read_csv(os.path.join(KIT_SRC, "sec1_mteb_360pairs_master.csv"))
    df_b34 = pd.read_csv(os.path.join(KIT_SRC, "sec1b_mteb_bootstrap_10000.csv"))
    df_80g = pd.read_csv(os.path.join(KIT_SRC, "supp_fig3c_banking77_80draws_gaps.csv"))
    df_80m = pd.read_csv(os.path.join(KIT_SRC, "supp_fig3c_banking77_8batch_means.csv"))
    df_80s = pd.read_csv(os.path.join(KIT_SRC, "b1_80draws_confirmation_summary.csv"))
    df_nom = pd.read_csv(os.path.join(KIT_SRC, "a2_a3_nomic_pr5992_3layer_replay.csv"))
    df_b2 = pd.read_csv(os.path.join(KIT_SRC, "b2_dev_scale_swap_summary.csv"))
    df_b1 = pd.read_csv(os.path.join(ROOT, "outputs/v11_6/B_scale/b1_equivalence_compensation_check.csv"))
    df_b3 = pd.read_csv(os.path.join(KIT_SRC, "b3_downstream_user_matrix.csv"))
    df_c1 = pd.read_csv(os.path.join(KIT_SRC, "c1_external_primary_and_scopes.csv"))
    df_prim = pd.read_csv(os.path.join(ROOT, "outputs/v11_6/C_external/design116_out/primary.csv"))
    df_2c = pd.read_csv(os.path.join(KIT_SRC, "supp_fig2c_cifar100_gain_ci95.csv"))
    df_6a = pd.read_csv(os.path.join(KIT_SRC, "supp_fig6a_repeat_deltas_ci95.csv"))
    df_6b = pd.read_csv(os.path.join(KIT_SRC, "supp_fig6b_triage_3bars.csv"))

    df_v117_t1 = pd.read_csv(os.path.join(ROOT, "outputs/v11_7/table1_model_config_and_feature_qc.csv"))
    df_v117_t2 = pd.read_csv(os.path.join(ROOT, "outputs/v11_7/table2_24_task_model_cells.csv"))
    df_v117_t3 = pd.read_csv(os.path.join(ROOT, "outputs/v11_7/table3_all_60_pairs_simultaneous.csv"))
    df_v117_t4 = pd.read_csv(os.path.join(ROOT, "outputs/v11_7/table4_summary_by_task_and_group.csv"))

    # --- Source_Data_Fig1.xlsx ---
    d5_in = np.load(os.path.join(ROOT, "outputs/v11_5/C_deploy/deploy_input.npz"), allow_pickle=False)
    d5_ex = np.load(os.path.join(ROOT, "outputs/v11_5/C_deploy/deploy_extra_fixed_and_vis.npz"), allow_pickle=False)
    d6_in = np.load(os.path.join(ROOT, "outputs/v11_6/C_external/input.npz"), allow_pickle=False)
    # Banking77 ep means (simcse_unsup=7, labse=3 in V11.5; task idx 1)
    b77_ep = pd.DataFrame({
        "episode": np.arange(24),
        "simcse_unsup_fixed_pct": np.round(d5_ex["y_fixed_1"][:, 7, :].mean(1) * 100, 4),
        "labse_fixed_pct": np.round(d5_ex["y_fixed_1"][:, 3, :].mean(1) * 100, 4),
        "simcse_unsup_tuned_pct": np.round(d5_in["y1"][:, 7, :].mean(1) * 100, 4),
        "labse_tuned_pct": np.round(d5_in["y1"][:, 3, :].mean(1) * 100, 4),
    })
    b77_ep["gap_fixed_pp"] = np.round(b77_ep["simcse_unsup_fixed_pct"] - b77_ep["labse_fixed_pct"], 4)
    b77_ep["gap_tuned_pp"] = np.round(b77_ep["simcse_unsup_tuned_pct"] - b77_ep["labse_tuned_pct"], 4)
    b77_sum = pd.DataFrame([
        {"task": "Banking77", "encoder": "SimCSE-U (unsupervised)", "fixed_C1_pct": round(b77_ep["simcse_unsup_fixed_pct"].mean(), 4), "tuned_val_pct": round(b77_ep["simcse_unsup_tuned_pct"].mean(), 4)},
        {"task": "Banking77", "encoder": "LaBSE", "fixed_C1_pct": round(b77_ep["labse_fixed_pct"].mean(), 4), "tuned_val_pct": round(b77_ep["labse_tuned_pct"].mean(), 4)},
    ])
    # CLINC150 ep means (mpnet=5, gtr=3 in V11.6)
    cl_ep = pd.DataFrame({
        "episode": np.arange(24),
        "mpnet_fixed_pct": np.round(d6_in["correct"][:, 0, 5, :].mean(1) * 100, 4),
        "gtr_fixed_pct": np.round(d6_in["correct"][:, 0, 3, :].mean(1) * 100, 4),
        "mpnet_tuned_pct": np.round(d6_in["correct"][:, 1, 5, :].mean(1) * 100, 4),
        "gtr_tuned_pct": np.round(d6_in["correct"][:, 1, 3, :].mean(1) * 100, 4),
    })
    cl_ep["gap_fixed_pp"] = np.round(cl_ep["mpnet_fixed_pct"] - cl_ep["gtr_fixed_pct"], 4)
    cl_ep["gap_tuned_pp"] = np.round(cl_ep["mpnet_tuned_pct"] - cl_ep["gtr_tuned_pct"], 4)
    cl_sum = pd.DataFrame([
        {"task": "CLINC150", "encoder": "MPNet", "fixed_C1_pct": round(cl_ep["mpnet_fixed_pct"].mean(), 4), "tuned_val_pct": round(cl_ep["mpnet_tuned_pct"].mean(), 4)},
        {"task": "CLINC150", "encoder": "GTR-T5-Base", "fixed_C1_pct": round(cl_ep["gtr_fixed_pct"].mean(), 4), "tuned_val_pct": round(cl_ep["gtr_tuned_pct"].mean(), 4)},
    ])
    write_excel(os.path.join(SD_DIR, "Source_Data_Fig1.xlsx"), [
        ("Panel_b_Summary", "Fig. 1b: Banking77 SimCSE-U vs LaBSE (24-episode means)", "Mean test accuracy (%) under fixed C=1 vs validation-tuned C.", b77_sum),
        ("Panel_b_24Episodes", "Fig. 1b: Banking77 per-episode accuracies (n=24)", "Exact per-episode downstream test accuracies (%).", b77_ep),
        ("Panel_c_Summary", "Fig. 1c: CLINC150 MPNet vs GTR-T5-Base (24-episode means)", "Mean test accuracy (%) under fixed C=1 vs validation-tuned C; lead narrows 89% (1.42 -> 0.16 pp).", cl_sum),
        ("Panel_c_24Episodes", "Fig. 1c: CLINC150 per-episode accuracies (n=24)", "Exact per-episode downstream test accuracies (%).", cl_ep),
    ])

    # --- Source_Data_Fig2.xlsx ---
    df_2b = pd.DataFrame([
        {"category": "Gap changed, same winner", "count": int(df_420["gap_without_sign"].sum()), "share_of_420_pct": round(100 * df_420["gap_without_sign"].mean(), 2)},
        {"category": "Gap changed, winner switched", "count": int((df_420["changed_gap"] & df_420["changed_sign"]).sum()), "share_of_420_pct": round(100 * (df_420["changed_gap"] & df_420["changed_sign"]).mean(), 2)},
        {"category": "Switch only (gap CI includes 0)", "count": int((~df_420["changed_gap"] & df_420["changed_sign"]).sum()), "share_of_420_pct": round(100 * (~df_420["changed_gap"] & df_420["changed_sign"]).mean(), 2)},
        {"category": "Neither detected", "count": int((~df_420["changed_gap"] & ~df_420["changed_sign"]).sum()), "share_of_420_pct": round(100 * (~df_420["changed_gap"] & ~df_420["changed_sign"]).mean(), 2)},
        {"category": "Total detected gap changes", "count": int(df_420["changed_gap"].sum()), "share_of_420_pct": round(100 * df_420["changed_gap"].mean(), 2)},
        {"category": "Total gap CI > 1 pp (all / same winner)", "count": int(df_420["lower_bound_over1"].sum()), "share_of_420_pct": round(100 * df_420["over1_without_sign"].sum() / max(df_420["lower_bound_over1"].sum(), 1), 2)},
    ])
    df_2d = df_v117_t3[df_v117_t3["pair_type"] == "new_vs_new"].copy()
    write_excel(os.path.join(SD_DIR, "Source_Data_Fig2.xlsx"), [
        ("Panel_a_420_Pairs", "Fig. 2a: All 420 pairwise comparisons across 9 text + 1 vision tasks", "Exploratory approximate global 95% simultaneous intervals (10,000 crossed resamples, 10-task Bonferroni).", df_420),
        ("Panel_b_Counts", "Fig. 2b: Mutually exclusive outcome breakdown", "94 of 107 detected gap changes preserved the winning encoder; 42 of 50 (>1 pp) preserved the winner.", df_2b),
        ("Panel_c_CIFAR100_Vision", "Fig. 2c: Six unit-length (RMS=1.0) vision encoders on CIFAR-100 coarse", "Mean tuning gain (pp) with pointwise 95% crossed bootstrap intervals (10,000 resamples).", df_2c),
        ("Panel_d_Contemporary_24", "Fig. 2d: 24 pairwise comparisons among 4 contemporary unit-length encoders (2024-2026)", "Global 95% simultaneous intervals cover all 60 panel comparisons (4-task Bonferroni, 98.75th pct).", df_2d),
        ("Panel_d_All_60_Ref", "Fig. 2d reference: Complete 60-pair contemporary + historical anchor family", "Includes 24 new_vs_new, 32 new_vs_hist, and 4 hist_vs_hist anchor checks.", df_v117_t3),
    ])

    # --- Source_Data_Fig3.xlsx ---
    write_excel(os.path.join(SD_DIR, "Source_Data_Fig3.xlsx"), [
        ("Panel_a_MTEB_360", "Fig. 3a: Historical MTEB replay across 8 English tasks x 10 encoders (360 pairs)", "Fixed C=1 vs 4-fold CV wide grid; 30/360 reversed (5 >=1 pp each way).", df_360),
        ("Panel_b_Counterfactual", "Fig. 3b: Counterfactual 40-draw resampling on 34 numerically matched close pairs", "Task-weighted reversal rates and 95% conditional bootstrap CIs (10,000 resamples).", df_b34),
        ("Panel_c_Batch_Means", "Fig. 3c: Banking77 SimCSE-U vs LaBSE 8 sequential 10-draw batch means", "Mean accuracy gap (SimCSE-U minus LaBSE, pp) per 10-draw batch.", df_80m),
        ("Panel_c_80_Indiv_Draws", "Fig. 3c: All 80 individual draw gaps underlying the 8 batch means", "Individual draw gaps (pp) under Fixed C=1 and Tuned 4-fold CV.", df_80g),
        ("Panel_d_80Draw_Summary", "Fig. 3d: Prespecified directional disagreement counts across 80 fresh draws", "Multiplicity-adjusted threshold = 69/80 (one-sided exact binomial vs 0.75 null).", df_80s),
    ])

    # --- Source_Data_Fig4.xlsx ---
    df_crms = pd.DataFrame([
        {"model": "embeddinggemma_300m", "release_year": 2025, "raw_rms_clinc150_train": 1.000, "centered_rms_clinc150_train": 0.815},
        {"model": "bge_m3", "release_year": 2024, "raw_rms_clinc150_train": 1.000, "centered_rms_clinc150_train": 0.744},
        {"model": "qwen3_emb_06b", "release_year": 2025, "raw_rms_clinc150_train": 1.000, "centered_rms_clinc150_train": 0.693},
        {"model": "jina_v5_nano_clf", "release_year": 2026, "raw_rms_clinc150_train": 1.000, "centered_rms_clinc150_train": 0.453},
    ])
    write_excel(os.path.join(SD_DIR, "Source_Data_Fig4.xlsx"), [
        ("Panel_a_b_Nomic_PR5992", "Fig. 4a-b: MTEB PR #5992 code replay for nomic-embed-text-v1.5 across 8 English tasks", "Paired accuracy shifts (after minus before fix, pp) and C~768 100% label compensation check.", df_nom),
        ("Panel_c_Scale_Swap", "Fig. 4c: MassiveIntent fold-local scalar scale-exchange intervention (MPNet vs SimCSE-Sup, C=0.1)", "24 episodes x 12 development splits; q~4.90; winner flips in 23/24 episodes at B=12 (DiD=+15.44 pp).", df_b2),
        ("Equivalence_12Folds", "Fig. 4c QC: Direct 12-fold equivalence & compensation verification", "0 prediction label diffs across 12 fixed folds; max probability diff = 8.09e-5.", df_b1),
        ("CLINC150_Centered_RMS", "Main text Section 3: Full-train (n=15,000) raw vs centered RMS on CLINC150", "All four contemporary models have raw RMS=1.000 yet differ in centered dispersion.", df_crms),
    ])

    # --- Source_Data_Fig5.xlsx ---
    with open(os.path.join(ROOT, "outputs/v11_6/C_external/c1_overlap_sensitivity.json"), "r", encoding="utf-8") as f:
        ov_c = json.load(f)
    df_ov = pd.DataFrame([ov_c])
    write_excel(os.path.join(SD_DIR, "Source_Data_Fig5.xlsx"), [
        ("Panel_b_MassiveIntent", "Fig. 5b: MassiveIntent downstream user matrix (exchanged vs native dev selection, native features)", "Tuned vs Fixed C=0.1 contrast = 8.33 pp [7.14, 9.41]; includes R_full and half-size R_train controls.", df_b3),
        ("Panel_c_CLINC150_Prim", "Fig. 5c: CLINC150 prespecified primary test (official design116.py output)", "J = (d_T - d_F)/2 = +0.159 pp [0.071, 0.267]; 95% CI for J, 97.5% CIs for d_F and d_T.", df_prim),
        ("Panel_c_All_Scopes", "Fig. 5c detail: All CLINC150 scopes (primary avg, pair1, pair2, secondary pair, full 10-encoder panel)", "Full 10-encoder panel selected MPNet in 24/24 episodes under both rules.", df_c1),
        ("Panel_c_NoOverlap", "Fig. 5c sensitivity: Removing 2/4,500 train-test normalized-text overlaps", "Primary J unchanged (+0.1596 pp [+0.0711, +0.2691]).", df_ov),
    ])

    # --- Source_Data_Fig6.xlsx ---
    df_6c = df_420[(df_420["task"] == "CLINC150") & (df_420["modelA"] == "mpnet_base") & (df_420["modelB"] == "gtr_t5_base")].copy()
    if len(df_6c) == 0:
        df_6c = df_420[(df_420["task"] == "CLINC150") & (df_420["modelB"] == "mpnet_base") & (df_420["modelA"] == "gtr_t5_base")].copy()
    write_excel(os.path.join(SD_DIR, "Source_Data_Fig6.xlsx"), [
        ("Panel_a_Repeat_Curves", "Fig. 6a: Downstream accuracy change vs B=1 split (B=1,3,6,12) with 95% crossed CIs at B=12", "Banking77 (SimCSE-U vs LaBSE, C=10) diverges; CLINC150 (prespecified pairs, C=1) benefits both users.", df_6a),
        ("Panel_b_Triage_3Bars", "Fig. 6b: Retrospective screen of 360 historical MTEB pairs across two downstream batches", "Protocol-reversed 9/30 (30.0%) vs task-matched smallest gaps 4/30 (13.3%) vs unreversed 6/330 (1.8%).", df_6b),
        ("Panel_c_Report_Example", "Fig. 6c: Dual-rule reporting example (CLINC150 MPNet vs GTR-T5-Base, 10-encoder pool)", "Fixed lead 1.42 pp, tuned lead 0.16 pp, change -1.27 pp [-2.02, -0.51].", df_6c),
    ])

    # --- Extended Data Source Data Workbooks (ED Figs 1-6) ---
    # ED Fig 1: MTEB 360 reversal rates by published gap bin
    def gap_bin(g):
        g = abs(float(g))
        if g < 0.1: return "<0.1 pp"
        if g < 2.0: return "0.1 to <2 pp"
        if g < 5.0: return "2 to <5 pp"
        return ">=5 pp"
    df_360_b = df_360.copy()
    df_360_b["gap_bin_clean"] = df_360_b["abs_paper_g"].map(gap_bin)
    # Exact 180 numerically matched screen (grade A: both scores within 1 pp & same order for >=0.1 pp)
    df_360_b["numerically_matched"] = (df_360_b["numeric_grade_v10_4"] == "A")
    bins_order = ["<0.1 pp", "0.1 to <2 pp", "2 to <5 pp", "≥5 pp"]
    df_360_b["gap_bin_clean"] = df_360_b["gap_bin_clean"].replace({">=5 pp": "≥5 pp"})
    ed1_rows = []
    for b in bins_order:
        sub_all = df_360_b[df_360_b["gap_bin_clean"] == b]
        n_all = len(sub_all)
        r_all = int(sub_all["flip_PW"].astype(bool).sum())
        sub_m = sub_all[sub_all["numerically_matched"]]
        n_m, r_m = len(sub_m), int(sub_m["flip_PW"].astype(bool).sum())
        ed1_rows.append({
            "published_gap_bin": b,
            "all360_reversals": r_all, "all360_total": n_all, "all360_rate_pct": round(100 * r_all / max(n_all, 1), 2),
            "matched180_reversals": r_m, "matched180_total": n_m, "matched180_rate_pct": round(100 * r_m / max(n_m, 1), 2),
        })
    df_ed1 = pd.DataFrame(ed1_rows)
    write_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig1.xlsx"), [
        ("Gap_Stratified_Rates", "Extended Data Fig. 1: Historical MTEB reversal rates by published gap bin", "0/198 pairs separated by >=5 pp reversed order.", df_ed1),
        ("All_360_Pairs_Raw", "All 360 task-encoder pairs with published gap bin", "Underlying pairwise replay data.", df_360_b),
    ])

    # ED Fig 2: SpanishSentiment.v2 historical archive (105 mixed + 10 v2.11.2)
    df_sp_all = pd.read_csv(os.path.join(ROOT, "outputs/v11_3/C/c2_complete_dedup_SpanishSentimentClassification_v2.csv"))
    df_sp_v211 = df_sp_all[df_sp_all["mteb_version"] == "2.11.2"].copy().reset_index(drop=True)
    df_sp_sum = pd.read_csv(os.path.join(ROOT, "outputs/v11_2/secA_mteb_incident/a4_spanish_v2_replay_summary.csv"))
    write_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig2.xlsx"), [
        ("Replay_Summary", "Extended Data Fig. 2: Nomic v1.5 SpanishSentiment.v2 & SpanishNews.v2 replay summary", "Mixed-version archive rank #61 -> #57 (105 models); within-version v2.11.2 rank #7 -> #7 (10 models).", df_sp_sum),
        ("Within_v2_11_2_10Models", "All 10 archived models evaluated under MTEB v2.11.2 on SpanishSentiment.v2", "Same-version cohort.", df_sp_v211),
        ("Mixed_Archive_105Models", "All 105 deduplicated archived models on SpanishSentiment.v2", "Multi-version mixed archive.", df_sp_all),
    ])

    # ED Fig 3: CIFAR-100 mild 3x class imbalance minority recall + waterfall decomposition
    df_v_raw = pd.read_csv(os.path.join(ROOT, "outputs/v11_2/secC_visual/c1_visual_40draws_raw.csv"))
    df_v_dec = pd.read_csv(os.path.join(ROOT, "outputs/v11_3/D/d1_visual_isolated_decomp_summary.csv"))
    df_v_h = pd.read_csv(os.path.join(ROOT, "outputs/v11_2/secC_visual/c2_4confirmatory_hypotheses.csv"))
    write_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig3.xlsx"), [
        ("Waterfall_Decomp", "Extended Data Fig. 3b: Counterfactual refit vs encoder-choice decomposition (CIFAR-100)", "L2__skew: total +40.42 pp = +38.69 pp refit (95.7%) + +1.72 pp encoder choice (4.3%).", df_v_dec),
        ("Confirmatory_H1_H4", "Extended Data Fig. 3a: Confirmatory hypotheses including minority-class recall recovery (+49.43 pp)", "240/240 fixed fits predicted 0 items into the 6 minority classes (0% -> 49.43% recall).", df_v_h),
        ("Raw_40Draws_Vision", "Raw 40-draw per-model accuracy and minority recall records", "All 6 vision encoders across 40 draws.", df_v_raw),
    ])

    # ED Fig 4: Additional repetition trajectories (MassiveIntent S1 + CIFAR-100 all 20 subpanels)
    df_s1 = pd.read_csv(os.path.join(ROOT, "outputs/v11_6/A_old/a1_s1_massiveintent_recheck.csv"))
    df_v20 = pd.read_csv(os.path.join(ROOT, "outputs/v11_6/A_old/a3_vision_all20_subpanels.csv"))
    write_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig4.xlsx"), [
        ("MassiveIntent_Repeat", "Extended Data Fig. 4a: Secondary MassiveIntent repeat trajectory (C=0.1 vs C=1, B=1,3,6,12)", "Both prefix and exhaustive subsets across 24 episodes.", df_s1),
        ("CIFAR100_All20_Subpanels", "Extended Data Fig. 4b: Full 6-encoder panel + all 20 three-encoder CIFAR-100 subpanels", "L2__skew and L2__uniform; only 1/20 subpanels exceeded 1 pp gap at B=10.", df_v20),
    ])

    # ED Fig 5: Equal-resource multi-protocol allocation negative results (V11.4 + V11.5)
    df_v114_t = pd.read_csv(os.path.join(ROOT, "outputs/v11_4/C_budget/c2_per_task_results.csv"))
    df_v114_a = pd.read_csv(os.path.join(ROOT, "outputs/v11_4/C_budget/c2_aggregate_comparisons.csv"))
    df_v115_t = pd.read_csv(os.path.join(ROOT, "outputs/v11_5/D_stats/d1_per_task_summary.csv"))
    write_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig5.xlsx"), [
        ("Equal_CPU_Aggregate", "Extended Data Fig. 5a: Equal-CPU and equal-12-fit aggregate comparisons across 8 MTEB tasks", "M vs S equal CPU = -0.228 pp [-0.710, +0.228]; equal 12 fits = -0.05 pp [-0.44, +0.33].", df_v114_a),
        ("Equal_CPU_PerTask", "Extended Data Fig. 5a: Per-task downstream accuracy differences across 8 MTEB tasks", "24 episodes per task.", df_v114_t),
        ("Split_Rotating_PerTask", "Extended Data Fig. 5b: Split-rotating allocation sensitivity across 8 MTEB tasks (H1-H3 unconfirmed)", "24 fresh episodes per task.", df_v115_t),
    ])

    # ED Fig 6: Contemporary 2024-2026 text embedding panel (6 models x 4 tasks + Jina 24-ep CLINC150)
    jina_ep = []
    for e in range(24):
        d = np.load(os.path.join(ROOT, "outputs/v11_7/checkpoints", f"jina_v5_nano_clf__CLINC150__ep{e:02d}.npz"), allow_pickle=False)
        aF = float(d["corr_F"].mean() * 100.0)
        aT = float(d["corr_T"].mean() * 100.0)
        jina_ep.append({"episode": e, "fixed_C1_pct": round(aF, 4), "tuned_pct": round(aT, 4), "gain_pp": round(aT - aF, 4), "chosen_C": float(d["chosen_C"])})
    df_jina_ep = pd.DataFrame(jina_ep)
    write_excel(os.path.join(SD_DIR, "Source_Data_Extended_Data_Fig6.xlsx"), [
        ("24_Task_Model_Cells", "Extended Data Fig. 6: All 24 task-model cells (4 contemporary + 2 historical anchors x 4 tasks)", "Fixed C=1, validation-tuned accuracy (%), tuning gain (pp), and 95% crossed bootstrap CIs.", df_v117_t2),
        ("All_60_Pairs_SimulCI", "Complete 60 pairwise comparisons with global 95% simultaneous intervals (4-task Bonferroni)", "12/24 new_vs_new detected (all 12 narrowed; 0/24 flips; 5/12 excluding Jina).", df_v117_t3),
        ("Summary_By_Task_Group", "Summary counts by task and comparison group", "4/4 tasks preserved complete contemporary ordering; Emotion control 0/15.", df_v117_t4),
        ("Jina_CLINC150_24Eps", "Jina v5 Text Nano on CLINC150 across all 24 episodes", "Gain ranged 24.42 to 27.93 pp; C=100 selected in 24/24 episodes.", df_jina_ep),
        ("Model_Config_QC", "Model configurations, prompts, dimensions, RMS norms, truncation and warnings", "All 4 contemporary models: RMS=1.0000, 0 truncations, 0 solver warnings.", df_v117_t1),
    ])

    # --- Extended_Data_Tables.xlsx (ED Tables 1-4) ---
    df_disj = pd.read_csv(os.path.join(FA_DIR, "disjoint_test_sensitivity.csv"))
    ed_t1 = df_disj.groupby(["starting_batch", "threshold"]).agg(
        mean_n_pairs=("n", "mean"),
        mean_sign_agreement_pct=("fraction", lambda s: round(float(s.mean() * 100), 2)),
        p05_pct=("fraction", lambda s: round(float(np.percentile(s, 5) * 100), 2)),
        p95_pct=("fraction", lambda s: round(float(np.percentile(s, 95) * 100), 2)),
    ).reset_index()
    ed_t1["starting_batch"] = ed_t1["starting_batch"].map({114: "Earlier_batch -> Later_batch", 115: "Later_batch -> Earlier_batch"})

    df_c2_dir = pd.read_csv(os.path.join(ROOT, "outputs/v11_6/C_external/c2_direct_user_encoder_comparisons.csv"))
    df_180 = pd.read_csv(os.path.join(ROOT, "outputs/v11_5/A_qc/a_180_propagated_denominators.csv"))
    df_star = pd.DataFrame([
        {"study": "StarEmbed (ICML 2026)", "model": "Chronos", "metric": "Macro-F1 (%)", "fixed_pct": 61.37, "tuned_pct": 62.66, "change_pp": "+1.29 [+0.13, +2.45]", "ranking_note": "Chronos > Chronos-Bolt unchanged (gap diff +0.29 [-1.33, +1.84])"},
        {"study": "StarEmbed (ICML 2026)", "model": "Chronos-Bolt", "metric": "Macro-F1 (%)", "fixed_pct": 58.01, "tuned_pct": 59.02, "change_pp": "+1.01 [-0.10, +2.11]", "ranking_note": "7,956 test variable-star light curves; 7 classes"},
        {"study": "Histopathology (RedDino DSE)", "model": "6 vision models", "metric": "wF1 (%)", "fixed_pct": np.nan, "tuned_pct": np.nan, "change_pp": "+3.96 to +7.74 (local)", "ranking_note": "Did not match published reference scores closely enough to audit published rankings"},
    ])
    write_excel(os.path.join(SUB_DIR, "Extended_Data_Tables.xlsx"), [
        ("ED_Table1_SplitHalf", "Extended Data Table 1: Cross-batch disjoint test-half sensitivity (500 random 50/50 partitions, 375 pairs)", "77/77 detected primary pairs also matched sign across full batches.", ed_t1),
        ("ED_Table2_MassiveIntent", "Extended Data Table 2: Complete MassiveIntent downstream user matrix (R_full and half-size R_train)", "Includes direct A-B gaps, selection accuracies, and train-test overlap-removed sensitivity.", df_b3),
        ("ED_Table3_CLINC150_Scopes", "Extended Data Table 3a: Complete CLINC150 external scopes (primary, pair1, pair2, secondary, full 10-encoder panel)", "Official 4,500 test items; overlap-removed sensitivity on 4,498 items yields J=+0.1596 pp.", df_c1),
        ("ED_Table3_CLINC150_Direct", "Extended Data Table 3b: Direct user-level encoder comparisons on identical R (CLINC150)", "Fixed (C=1) vs Tuned direct pairwise differences and simultaneous reversal counts.", df_c2_dir),
        ("ED_Table4a_LitAudit180", "Extended Data Table 4a: Stratified 180-paper literature audit (60 vision, 60 text, 60 medicine)", "Propagated after 30-paper exclusion re-audit; large unknown denominators preclude prevalence estimates.", df_180),
        ("ED_Table4b_ExternalCases", "Extended Data Table 4b: Independent scientific case studies (StarEmbed ICML 2026 and histopathology reconstruction)", "Boundary cases illustrating stable ranking under tuning (StarEmbed) and non-reproduced baseline.", df_star),
    ])
    print("\nDONE! All 12 Source Data Excel workbooks + Extended_Data_Tables.xlsx built cleanly!", flush=True)


if __name__ == "__main__":
    build_all_source_data()
