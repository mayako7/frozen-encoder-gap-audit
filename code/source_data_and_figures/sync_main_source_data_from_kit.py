from pathlib import Path
import os
import json
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
KIT = os.path.join(ROOT, "outputs", "submission_bundle", "main_figures_kit", "data")
SRC = os.path.join(KIT, "source")
F2D = os.path.join(KIT, "fig2d")
OUT_SD = os.path.join(ROOT, "outputs", "submission_bundle", "submission_package", "Source_Data_Excel")

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Arial", size=11, bold=True, color="1F4E78")
SUB_FONT = Font(name="Arial", size=9, italic=True, color="404040")
BODY_FONT = Font(name="Arial", size=9.5)
THIN_BORDER = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)

def write_excel(path, sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, title, note, df in sheets:
        ws = wb.create_sheet(title=name[:31])
        ws.cell(row=1, column=1, value=title).font = TITLE_FONT
        ws.cell(row=2, column=1, value=note).font = SUB_FONT
        cols = list(df.columns)
        for ci, c in enumerate(cols, 1):
            cell = ws.cell(row=4, column=ci, value=str(c))
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = THIN_BORDER
        ws.row_dimensions[4].height = 24
        for ri, row in enumerate(df.itertuples(index=False), 5):
            for ci, val in enumerate(row, 1):
                if pd.isna(val):
                    v = ""
                elif isinstance(val, (list, dict, tuple)):
                    v = str(val)
                else:
                    v = val
                cell = ws.cell(row=ri, column=ci, value=v)
                cell.font = BODY_FONT
                cell.border = THIN_BORDER
                if isinstance(v, float):
                    cell.number_format = "0.0000" if abs(v) < 10 else "0.00"
        ws.freeze_panes = "A5"
        for ci, c in enumerate(cols, 1):
            max_len = max([len(str(c))] + [len(str(x)) for x in df.iloc[:200, ci-1].tolist()])
            ws.column_dimensions[get_column_letter(ci)].width = min(max(max_len + 3, 11), 44)
    wb.save(path)
    print(f"  [XLSX] Synced {os.path.basename(path)} ({len(sheets)} tabs)")

def main():
    print("=== SYNCING SOURCE_DATA_FIG1..6.XLSX 1-TO-1 WITH FINALIZED 6-FIGURE KIT ===")
    df_enc = pd.read_csv(os.path.join(SRC, "encoders.csv"))
    df_420 = pd.read_csv(os.path.join(SRC, "complete_420.csv"))

    # ── Fig 1 ──────────────────────────────────────────────────────────
    # Exact endpoints plotted in Fig 1b (Banking77: SimCSE-U vs LaBSE) & Fig 1c (CLINC150: MPNet vs GTR)
    m_b77 = df_enc[(df_enc["task"].str.contains("Banking77")) & (df_enc["model"].isin(["simcse_unsup_bert", "labse"]))].copy()
    m_clinc = df_enc[(df_enc["task"].str.contains("CLINC150")) & (df_enc["model"].isin(["mpnet_base", "gtr_t5_base"]))].copy()
    f1_end = pd.concat([m_b77, m_clinc], ignore_index=True)

    f1_pairs = df_420[
        ((df_420["task"].str.contains("Banking77")) & (df_420["modelA"].isin(["simcse_unsup_bert", "labse"])) & (df_420["modelB"].isin(["simcse_unsup_bert", "labse"]))) |
        ((df_420["task"].str.contains("CLINC150")) & (df_420["modelA"].isin(["mpnet_base", "gtr_t5_base"])) & (df_420["modelB"].isin(["mpnet_base", "gtr_t5_base"])))
    ].copy()

    write_excel(os.path.join(OUT_SD, "Source_Data_Fig1.xlsx"), [
        ("Fig1b_c_Endpoints", "Source Data Fig. 1b,c: Fixed (C = 1) vs validation-tuned mean accuracy",
         "Means over n = 24 episodes per task. Fig. 1b: Banking77 SimCSE-U (80.68 -> 80.60%) vs LaBSE (77.58 -> 82.98%). Fig. 1c: CLINC150 MPNet (92.67 -> 93.91%) vs GTR-T5-Base (91.25 -> 93.75%).", f1_end),
        ("Fig1b_c_Pairwise_Gaps", "Source Data Fig. 1b,c: Pairwise accuracy gaps and simultaneous 95% intervals",
         "Exact pairwise gaps (fixed, tuned, delta_pp = tuned - fixed) and 10,000-replicate approximate simultaneous 95% CIs from the 420-pair audit.", f1_pairs),
        ("All_Encoders_10Tasks", "Reference: Mean fixed and tuned accuracies for all encoders across 10 primary tasks",
         "Full encoder-level table (n = 24 episodes per task) underlying Figs. 1 and 2.", df_enc),
    ])

    # ── Fig 2 ──────────────────────────────────────────────────────────
    df_2c = pd.read_csv(os.path.join(SRC, "supp_fig2c_cifar100_gain_ci95.csv"))
    df_2d_mat = pd.read_csv(os.path.join(F2D, "Fig2d_matrix_pp.csv"))
    df_2d_det = pd.read_csv(os.path.join(F2D, "Fig2d_detected_1_or_0.csv"))
    df_2d_24 = pd.read_csv(os.path.join(F2D, "Fig2d_24_comparisons.csv"))

    # Per-task summary matching Fig 2a right columns & Fig 2b stacked counts
    task_rows = []
    for t, g in df_420.groupby("task"):
        sig = g["changed_gap"].astype(bool)
        flp = g["changed_sign"].astype(bool)
        task_rows.append({
            "task": t,
            "n_pairs": len(g),
            "gap_changed_total": int(sig.sum()),
            "flips_total": int(flp.sum()),
            "gap_shift_only": int((sig & ~flp).sum()),
            "both_shift_and_flip": int((sig & flp).sum()),
            "switch_only": int((~sig & flp).sum()),
            "neither_detected": int((~sig & ~flp).sum()),
        })
    df_2ab_sum = pd.DataFrame(task_rows).sort_values(["gap_changed_total", "flips_total"], ascending=False)

    write_excel(os.path.join(OUT_SD, "Source_Data_Fig2.xlsx"), [
        ("Fig2a_b_Task_Counts", "Source Data Fig. 2a,b: Per-task detectable gap-change and rank-switch counts (420 pairs)",
         "Exact counts plotted in Fig. 2a (right columns) and Fig. 2b stacked bars: 107 gap changed (94 shift only + 13 both), 29 rank switched (16 switch only + 13 both), 297 neither.", df_2ab_sum),
        ("Fig2a_All_420_Pairs", "Source Data Fig. 2a: All 420 unordered pairwise comparisons across 10 tasks",
         "Complete 420-pair table with fixed/tuned gaps, signed gap changes, approximate simultaneous 95% CIs (10,000 crossed bootstrap replicates, 10-task Bonferroni), and switch flags.", df_420),
        ("Fig2c_CIFAR100_UnitNorm", "Source Data Fig. 2c: Unit-length vision encoder tuning gains on CIFAR-100 coarse",
         "Mean tuning gains (pp) and pointwise 95% crossed bootstrap intervals for all 6 L2-normalized (RMS = 1.0) vision encoders (n = 24 episodes).", df_2c),
        ("Fig2d_2024_2026_Matrix", "Source Data Fig. 2d: Absolute gap-change matrix (pp) for 2024-2026 text encoders",
         "Absolute gap changes (pp) displayed in the Fig. 2d heatmap across Banking77, MassiveIntent, CLINC150, and Emotion (4 unit-length encoders, 24 pure new-vs-new pairs).", df_2d_mat),
        ("Fig2d_2024_2026_Detected", "Source Data Fig. 2d: Binary detection flags (1 = simultaneous 95% CI excludes zero)",
         "Binary flags colouring Fig. 2d tiles (teal = 1, light grey = 0; 12/24 detected, 0/24 rank reversals; simultaneous 95% CI adjusted across all 60 comparisons).", df_2d_det),
        ("Fig2d_2024_2026_24Pairs", "Source Data Fig. 2d: Full signed statistics and intervals for all 24 contemporary pairs",
         "Exact fixed gaps, tuned gaps, signed delta_pp, simultaneous 95% CIs, unadjusted 95% CIs, and narrowing direction for all 24 pure new-vs-new pairs.", df_2d_24),
    ])

    # ── Fig 3 ──────────────────────────────────────────────────────────
    df_3a = pd.read_csv(os.path.join(SRC, "sec1_mteb_360pairs_master.csv"))
    df_3b = pd.read_csv(os.path.join(SRC, "sec1b_mteb_bootstrap_10000.csv"))
    df_3c_b = pd.read_csv(os.path.join(SRC, "supp_fig3c_banking77_8batch_means.csv"))
    df_3c_d = pd.read_csv(os.path.join(SRC, "supp_fig3c_banking77_80draws_gaps.csv"))
    df_3d = pd.read_csv(os.path.join(SRC, "b1_80draws_confirmation_summary.csv"))

    write_excel(os.path.join(OUT_SD, "Source_Data_Fig3.xlsx"), [
        ("Fig3a_MTEB_360_Pairs", "Source Data Fig. 3a: Historical MTEB replay across 360 pairwise comparisons (8 tasks)",
         "30/360 reversed order (5 with >=1 pp estimated margin in both directions, 25 other reversals, 330 unchanged/tied).", df_3a),
        ("Fig3b_Bootstrap_34_vs_17", "Source Data Fig. 3b: Resampling vs protocol-switch reversal rates (0.1 to <2 pp)",
         "Task-weighted reversal rates and conditional 95% bootstrap intervals (10,000 draw resamples) for all 6 tasks (34 pairs: 6.0% -> 17.0%, +11.00 pp) and excluding Banking77 & MassiveIntent (17 pairs: 6.0% -> 6.7%, +0.69 pp).", df_3b),
        ("Fig3c_Banking77_8Batches", "Source Data Fig. 3c: Ten-draw batch means on Banking77 (SimCSE-U minus LaBSE)",
         "Eight consecutive batches of 10 fresh draws under fixed C = 1 (all positive) and 4-fold cross-validation (all negative).", df_3c_b),
        ("Fig3c_Banking77_80Draws", "Source Data Fig. 3c: Individual 80-draw accuracy differences on Banking77",
         "All 80 individual paired draws underlying the translucent points and 8 batch means in Fig. 3c (77/80 opposite winners).", df_3c_d),
        ("Fig3d_80Draws_Confirm", "Source Data Fig. 3d: Prespecified 80-draw directional disagreement counts",
         "Counts of draws favouring prespecified opposite winners across three pairs (77/80, 72/80, 68/80 vs Bonferroni-adjusted threshold 69/80).", df_3d),
    ])

    # ── Fig 4 ──────────────────────────────────────────────────────────
    df_4b = pd.read_csv(os.path.join(SRC, "a2_a3_nomic_pr5992_3layer_replay.csv"))
    df_4c = pd.read_csv(os.path.join(SRC, "supp_fig4c_massiveintent_scale_swap_clean.csv"))
    df_4c_raw = pd.read_csv(os.path.join(SRC, "b2_dev_scale_swap_summary.csv"))
    df_rms = pd.DataFrame([
        {"encoder": "Jina v5 Text Nano (classification)", "task": "CLINC150", "n_train_items": 15000, "unit_L2_RMS": 1.0, "centered_RMS": 0.4530},
        {"encoder": "Qwen3-Embedding-0.6B", "task": "CLINC150", "n_train_items": 15000, "unit_L2_RMS": 1.0, "centered_RMS": 0.6930},
        {"encoder": "BGE-M3", "task": "CLINC150", "n_train_items": 15000, "unit_L2_RMS": 1.0, "centered_RMS": 0.7440},
        {"encoder": "EmbeddingGemma-300M", "task": "CLINC150", "n_train_items": 15000, "unit_L2_RMS": 1.0, "centered_RMS": 0.8150},
    ])

    write_excel(os.path.join(OUT_SD, "Source_Data_Fig4.xlsx"), [
        ("Fig4a_b_Nomic_PR5992", "Source Data Fig. 4a,b: MTEB PR #5992 replay & C = 768 compensation across 8 tasks",
         "Pre-fix vs post-fix accuracy changes (pp, 95% paired crossed bootstrap CI), exact C = 768 compensation label agreement (100% on all 8 tasks), and max absolute logit difference (0.001270 -> 0.0013).", df_4b),
        ("Fig4c_Scale_Swap_Bars", "Source Data Fig. 4c: MassiveIntent rescaling intervention (MPNet minus SimCSE-Sup at C = 0.1)",
         "Mean development accuracy gaps across 24 episodes (12 splits each): Native (-1.81 pp), Both at MPNet scale (+7.32 pp), Both at SimCSE-Sup scale (+4.50 pp), Exchanged (+13.64 pp).", df_4c),
        ("Fig4c_Scale_Swap_Full", "Source Data Fig. 4c: Full scale-swap summary statistics and episode win counts",
         "Complete development-pool intervention summary including mean q (~4.90) and episode selection frequencies (23/24 recommendation flips).", df_4c_raw),
        ("CLINC150_Centered_RMS", "Reference: Full-training-set centered RMS distances on CLINC150 (15,000 items)",
         "Root mean square distance from the mean vector for the four unit-length contemporary encoders discussed alongside Fig. 4.", df_rms),
    ])

    # ── Fig 5 ──────────────────────────────────────────────────────────
    df_5b = pd.read_csv(os.path.join(SRC, "b3_downstream_user_matrix.csv"))
    df_5c = pd.read_csv(os.path.join(SRC, "c1_external_primary_and_scopes.csv"))

    write_excel(os.path.join(OUT_SD, "Source_Data_Fig5.xlsx"), [
        ("Fig5b_MassiveIntent_Users", "Source Data Fig. 5b: MassiveIntent downstream test accuracy (exchanged minus native selection)",
         "Downstream accuracy change (pp) and 95% crossed bootstrap CIs for Fixed C = 0.1 (-3.85), Fixed C = 1 (+2.77), Fixed C = 10 (+5.31), and Validation-tuned (+4.48) on full R pool, plus half-pool sensitivity rows.", df_5b),
        ("Fig5c_CLINC150_External", "Source Data Fig. 5c: Prespecified CLINC150 external validation (C = 10 minus C = 1 selection)",
         "Primary average over two prespecified pairs and n = 24 episodes (48 paired episodes): d_F = +0.057 (97.5% CI), d_T = +0.375 (97.5% CI), J = +0.159 (95% CI), plus individual pairs and full-panel scope.", df_5c),
    ])

    # ── Fig 6 ──────────────────────────────────────────────────────────
    df_6a = pd.read_csv(os.path.join(SRC, "supp_fig6a_repeat_deltas_ci95.csv"))
    df_6a_c3 = pd.read_csv(os.path.join(SRC, "c3_repeat_curves_B1_3_6_12.csv"))
    df_6a_c4 = pd.read_csv(os.path.join(SRC, "c4_banking77_c10_repeat.csv"))
    df_6b = pd.read_csv(os.path.join(SRC, "supp_fig6b_triage_3bars.csv"))
    df_6c = df_420[(df_420["task"].str.contains("CLINC150")) & (df_420["modelA"].isin(["mpnet_base", "gtr_t5_base"])) & (df_420["modelB"].isin(["mpnet_base", "gtr_t5_base"]))].copy()

    write_excel(os.path.join(OUT_SD, "Source_Data_Fig6.xlsx"), [
        ("Fig6a_Repeat_Deltas_CI95", "Source Data Fig. 6a: Downstream accuracy change vs B = 1 across B = 1, 3, 6, 12 splits",
         "Exact trajectories plotted in Fig. 6a with 95% crossed bootstrap CIs at B = 12 for Banking77 SimCSE-U vs LaBSE (C = 10: -0.97 fixed vs +0.68 tuned) and CLINC150 two prespecified pairs (C = 1: +0.29 fixed vs +0.93 tuned).", df_6a),
        ("Fig6a_CLINC150_FullCurves", "Source Data Fig. 6a (detail): CLINC150 repetition curves across scopes and selection C",
         "Complete B = 1, 3, 6, 12 downstream accuracy curves for CLINC150.", df_6a_c3),
        ("Fig6a_Banking77_FullCurve", "Source Data Fig. 6a (detail): Banking77 C = 10 repetition curve (SimCSE-U vs LaBSE)",
         "Complete B = 1, 3, 6, 12 selection consistency and downstream accuracy table for Banking77.", df_6a_c4),
        ("Fig6b_Triage_3Bars", "Source Data Fig. 6b: Retrospective protocol-divergence triage across 360 historical MTEB pairs",
         "Share of pairs showing recurring opposite fixed-vs-tuned downstream preferences across two resampling batches: Benchmark order reversed 9/30 (30.0%), Closest 30 pairs 4/30 (13.3%), No benchmark reversal 6/330 (1.8%).", df_6b),
        ("Fig6c_DualRule_CLINC150", "Source Data Fig. 6c: Dual-rule lead reporting template (CLINC150: MPNet minus GTR-T5-Base)",
         "Fixed lead +1.42 pp, validation-tuned lead +0.16 pp (89% narrowing), and paired lead change delta = -1.27 pp (approximate simultaneous 95% CI [-2.02, -0.51]).", df_6c),
    ])

    print("DONE! All Source_Data_Fig1..6.xlsx synced 1-to-1 with finalized Main Figures!")

if __name__ == "__main__":
    main()
