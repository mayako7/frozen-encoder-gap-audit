from pathlib import Path
"""
V11.7 Step 2: 10,000-rep Paired Crossed Bootstrap (BOOT_SEED=1170617), 4-Task Bonferroni
Simultaneous 95% CIs (98.75th pct per task), Historical Anchor Verification, 4 Deliverable Tables,
and V11.7_review_package.zip.
"""
import os
import json
import time
import zipfile
import hashlib
from itertools import combinations
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
OUT_DIR = os.path.join(ROOT, "outputs", "v11_7")
LOCK_DIR = os.path.join(OUT_DIR, "00_lock")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
EMB_DIR = os.path.join(ROOT, "data", "raw", "v11_7", "embs")

TASKS = ["Banking77", "MassiveIntent", "CLINC150", "Emotion"]
BOOT_SEED = 1170617
REPS = 10000
PER_TASK_Q = 98.75  # 100 * (1 - 0.05 / 4) for 4-task Bonferroni global 95% simultaneous CI


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_task_correct_arrays(task, new_models):
    """Returns dict model -> (corr_F (24, N_te), corr_T (24, N_te), chosen_C (24,)) + test labels (N_te,)."""
    d5_in = np.load(os.path.join(ROOT, "outputs", "v11_5", "C_deploy", "deploy_input.npz"), allow_pickle=False)
    d5_ex = np.load(os.path.join(ROOT, "outputs", "v11_5", "C_deploy", "deploy_extra_fixed_and_vis.npz"), allow_pickle=False)
    d6_in = np.load(os.path.join(ROOT, "outputs", "v11_6", "C_external", "input.npz"), allow_pickle=False)

    v115_tidx = {"Banking77": 1, "Emotion": 2, "MassiveIntent": 5}
    v115_midx = {"mpnet_base": 0, "gtr_t5_base": 4}
    v116_midx = {"mpnet_base": 5, "gtr_t5_base": 3}

    out = {}
    for m in new_models:
        cF_list, cT_list, cC_list = [], [], []
        for e in range(24):
            d = np.load(os.path.join(CKPT_DIR, f"{m}__{task}__ep{e:02d}.npz"), allow_pickle=False)
            cF_list.append(d["corr_F"])
            cT_list.append(d["corr_T"])
            cC_list.append(float(d["chosen_C"]))
        out[m] = (np.stack(cF_list, axis=0), np.stack(cT_list, axis=0), np.array(cC_list))

    # Historical anchors (exact frozen predictions from V11.5 / V11.6)
    for m in ("mpnet_base", "gtr_t5_base"):
        if task == "CLINC150":
            cF = d6_in["correct"][:, 0, v116_midx[m], :].astype(np.uint8)
            cT = d6_in["correct"][:, 1, v116_midx[m], :].astype(np.uint8)
        else:
            ti = v115_tidx[task]
            mi = v115_midx[m]
            cF = d5_ex[f"y_fixed_{ti}"][:, mi, :].astype(np.uint8)
            cT = d5_in[f"y{ti}"][:, mi, :].astype(np.uint8)
        out[m] = (cF, cT, np.full(24, np.nan))

    y_te = d6_in["labels"] if task == "CLINC150" else None
    return out, y_te


def main():
    t0 = time.perf_counter()
    with open(os.path.join(LOCK_DIR, "v11_7_protocol_lock.json"), "r", encoding="utf-8") as f:
        lock = json.load(f)
    new_models = lock["new_models_locked"]
    hist_models = lock["historical_anchors"]
    all_models = new_models + hist_models  # 6 models

    # Load Astra's complete_420.csv to cross-check the 4 historical anchor comparisons!
    astra_420_p = os.path.join(ROOT, "outputs", "v11_6", "NMI_Figures_Web_Handoff_Kit", "source", "complete_420.csv")
    df_420 = pd.read_csv(astra_420_p) if os.path.exists(astra_420_p) else None

    # Table 1: Model Config & Feature QC
    df_emb = pd.read_csv(os.path.join(OUT_DIR, "v11_7_embedding_qc_raw.csv"))
    df_fit = pd.read_csv(os.path.join(OUT_DIR, "v11_7_fit_timing_summary.csv"))
    t1_rows = []
    for m in new_models:
        sub_e = df_emb[df_emb["model"] == m]
        sub_f = df_fit[df_fit["model"] == m]
        rec = lock["models_preflight"][m]
        t1_rows.append({
            "model": m, "role": "new_2024_2025",
            "source": rec["source"], "config_sha256": rec["config_sha256"][:16],
            "dim": int(rec["preflight"]["dim"]),
            "dtype_exec": rec["preflight"]["dtype_exec"],
            "prompt_template": lock["prompt_templates"][m],
            "rms_train_mean": round(float(sub_e["rms_train"].mean()), 6),
            "rms_test_mean": round(float(sub_e["rms_test"].mean()), 6),
            "trunc_total": int(sub_e["trunc_train"].sum() + sub_e["trunc_test"].sum()),
            "trunc_rate_pct": round(float(sub_e["trunc_rate_pct"].mean()), 4),
            "bs1_vs_bs16_min_cos": rec["preflight"]["bs1_vs_bs16_min_cos"],
            "extract_wall_s_total": round(float(sub_e["extract_wall_s"].sum()), 1),
            "fit_cpu_s_total": round(float(sub_f["cpu_s"].sum()), 1),
            "warn_2000": int(sub_f["w2"].sum()), "warn_5000": int(sub_f["w5"].sum()),
        })
    for m in hist_models:
        t1_rows.append({
            "model": m, "role": "historical_anchor",
            "source": "cached_V10_4_V11_6", "config_sha256": "reused_locked",
            "dim": 768, "dtype_exec": "float32_cached",
            "prompt_template": "raw_text (historical MTEB)",
            "rms_train_mean": 1.0, "rms_test_mean": 1.0,
            "trunc_total": 0, "trunc_rate_pct": 0.0,
            "bs1_vs_bs16_min_cos": np.nan,
            "extract_wall_s_total": 0.0, "fit_cpu_s_total": 0.0,
            "warn_2000": 0, "warn_5000": 0,
        })
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(os.path.join(OUT_DIR, "table1_model_config_and_feature_qc.csv"), index=False)

    # Run 10,000-rep paired crossed bootstrap per task (BOOT_SEED = 1170617)
    t2_rows = []
    t3_rows = []
    t4_rows = []
    pred_archive = {}
    anchor_checks = []

    rng_master = np.random.default_rng(BOOT_SEED)
    # Deterministic per-task child seeds derived cleanly from BOOT_SEED
    task_seeds = {t: int(rng_master.integers(0, 2**31 - 1)) for t in TASKS}

    for task in TASKS:
        data_map, y_te = load_task_correct_arrays(task, new_models)
        K = len(all_models)
        E, N_te = data_map[all_models[0]][0].shape

        cF = np.stack([data_map[m][0] for m in all_models], axis=1).astype(np.float64)  # (24, 6, N_te)
        cT = np.stack([data_map[m][1] for m in all_models], axis=1).astype(np.float64)
        pred_archive[f"{task}__corr_F"] = cF.astype(np.uint8)
        pred_archive[f"{task}__corr_T"] = cT.astype(np.uint8)
        diff = cT - cF  # (24, 6, N_te)

        accF = cF.mean(axis=(0, 2)) * 100.0
        accT = cT.mean(axis=(0, 2)) * 100.0
        gain = diff.mean(axis=(0, 2)) * 100.0

        # 10,000 paired crossed resamples (shared across all 6 models and F/T!)
        rng = np.random.default_rng(task_seeds[task])
        boot_gain = np.empty((REPS, K), dtype=np.float64)
        if task == "CLINC150":
            groups = [np.flatnonzero(y_te == c) for c in range(150)]
            for j in range(0, REPS, 100):
                er = rng.multinomial(E, np.full(E, 1.0 / E), 100)
                ix = np.concatenate([rng.choice(g, size=(100, len(g))) for g in groups], axis=1)
                counts = np.bincount((ix + N_te * np.arange(100)[:, None]).ravel(), minlength=100 * N_te).reshape(100, N_te)
                tmp = np.einsum("bn,ekn->bek", counts, diff)
                boot_gain[j:j+100] = 100.0 * np.einsum("be,bek->bk", er, tmp) / (E * N_te)
        else:
            for j in range(0, REPS, 100):
                er = rng.multinomial(E, np.full(E, 1.0 / E), 100)
                ix = rng.integers(0, N_te, size=(100, N_te))
                counts = np.bincount((ix + N_te * np.arange(100)[:, None]).ravel(), minlength=100 * N_te).reshape(100, N_te)
                tmp = np.einsum("bn,ekn->bek", counts, diff)
                boot_gain[j:j+100] = 100.0 * np.einsum("be,bek->bk", er, tmp) / (E * N_te)

        # Within-task range of tuning-gain bootstrap errors -> 98.75th pct (4-task Bonferroni global 95% CI)
        err_gain = boot_gain - gain[None, :]  # (REPS, 6)
        max_delta_err = err_gain.max(axis=1) - err_gain.min(axis=1)
        radius_global95 = float(np.percentile(max_delta_err, PER_TASK_Q))

        # Table 2: 24 task-model cells
        for k, m in enumerate(all_models):
            lo, hi = np.percentile(boot_gain[:, k], [2.5, 97.5])
            t2_rows.append({
                "task": task, "model": m,
                "group": "new" if m in new_models else "historical",
                "acc_F_pct": round(float(accF[k]), 4),
                "acc_T_pct": round(float(accT[k]), 4),
                "gain_T_minus_F_pp": round(float(gain[k]), 4),
                "gain_ci95_lo": round(float(lo), 4),
                "gain_ci95_hi": round(float(hi), 4),
                "task_simul_radius_pp": round(radius_global95, 4),
            })

        # Table 3: all 15 pairs in this task
        for i, j in combinations(range(K), 2):
            mA, mB = all_models[i], all_models[j]
            isA_new = mA in new_models
            isB_new = mB in new_models
            if isA_new and isB_new:
                ptype = "new_vs_new"
            elif (not isA_new) and (not isB_new):
                ptype = "hist_vs_hist"
            else:
                ptype = "new_vs_hist"

            gF = float(accF[i] - accF[j])
            gT = float(accT[i] - accT[j])
            delta = float(gT - gF)  # == gain[i] - gain[j]
            lo_sim = delta - radius_global95
            hi_sim = delta + radius_global95
            # Unadjusted 95% pair CI
            d_boot = boot_gain[:, i] - boot_gain[:, j]
            lo_un, hi_un = np.percentile(d_boot, [2.5, 97.5])

            sig_global = (lo_sim > 0.0) or (hi_sim < 0.0)
            clears_1pp_global = (lo_sim > 1.0) or (hi_sim < -1.0)
            rank_flip = (gF * gT) < 0.0

            # Verify historical anchor vs complete_420.csv
            if ptype == "hist_vs_hist" and df_420 is not None:
                sub420 = df_420[
                    (df_420["task"].str.lower().str.replace("classification", "") == task.lower()) &
                    (((df_420["modelA"] == mA) & (df_420["modelB"] == mB)) |
                     ((df_420["modelA"] == mB) & (df_420["modelB"] == mA)))
                ]
                if len(sub420) == 1:
                    r0 = sub420.iloc[0]
                    sgn = 1.0 if r0["modelA"] == mA else -1.0
                    ref_d = float(r0["relative_gain"]) * sgn
                    anchor_checks.append({
                        "task": task, "pair": f"{mA}_vs_{mB}",
                        "v11_7_delta": round(delta, 6), "v11_6_420_delta": round(ref_d, 6),
                        "abs_diff": round(abs(delta - ref_d), 8),
                    })

            t3_rows.append({
                "task": task, "pair_type": ptype, "model_A": mA, "model_B": mB,
                "gF_A_minus_B_pp": round(gF, 4), "gT_A_minus_B_pp": round(gT, 4),
                "delta_pp": round(delta, 4),
                "simul95_lo": round(lo_sim, 4), "simul95_hi": round(hi_sim, 4),
                "unadj95_lo": round(float(lo_un), 4), "unadj95_hi": round(float(hi_un), 4),
                "sig_global95": bool(sig_global),
                "clears_1pp_global95": bool(clears_1pp_global),
                "rank_flip": bool(rank_flip),
                "sig_without_flip": bool(sig_global and (not rank_flip)),
            })

    df_t2 = pd.DataFrame(t2_rows)
    df_t3 = pd.DataFrame(t3_rows)
    df_t2.to_csv(os.path.join(OUT_DIR, "table2_24_task_model_cells.csv"), index=False)
    df_t3.to_csv(os.path.join(OUT_DIR, "table3_all_60_pairs_simultaneous.csv"), index=False)

    # Table 4: Summary by task & group
    for task in TASKS:
        sub2 = df_t2[df_t2["task"] == task]
        sub2_new = sub2[sub2["group"] == "new"]
        topF_all = sub2.loc[sub2["acc_F_pct"].idxmax(), "model"]
        topT_all = sub2.loc[sub2["acc_T_pct"].idxmax(), "model"]
        topF_new = sub2_new.loc[sub2_new["acc_F_pct"].idxmax(), "model"]
        topT_new = sub2_new.loc[sub2_new["acc_T_pct"].idxmax(), "model"]
        spread_all = float(sub2["gain_T_minus_F_pp"].max() - sub2["gain_T_minus_F_pp"].min())
        spread_new = float(sub2_new["gain_T_minus_F_pp"].max() - sub2_new["gain_T_minus_F_pp"].min())

        for gname, filt in [("ALL_15", df_t3["task"] == task),
                            ("new_vs_new_6", (df_t3["task"] == task) & (df_t3["pair_type"] == "new_vs_new")),
                            ("new_vs_hist_8", (df_t3["task"] == task) & (df_t3["pair_type"] == "new_vs_hist")),
                            ("hist_vs_hist_1", (df_t3["task"] == task) & (df_t3["pair_type"] == "hist_vs_hist"))]:
            s = df_t3[filt]
            t4_rows.append({
                "task": task, "slice": gname, "n_pairs": len(s),
                "n_sig_global95": int(s["sig_global95"].sum()),
                "n_sig_same_winner": int(s["sig_without_flip"].sum()),
                "n_rank_flip": int(s["rank_flip"].sum()),
                "n_clears_1pp_global95": int(s["clears_1pp_global95"].sum()),
                "max_abs_delta_pp": round(float(s["delta_pp"].abs().max()), 4),
                "gain_spread_pp": round(spread_new if "new_vs_new" in gname else spread_all, 4),
                "top1_F_to_T": f"{topF_new} -> {topT_new}" if "new_vs_new" in gname else f"{topF_all} -> {topT_all}",
            })
    # Totals across all 4 tasks
    for gname, filt in [("TOTAL_ALL_60", np.ones(len(df_t3), dtype=bool)),
                        ("TOTAL_new_vs_new_24", df_t3["pair_type"] == "new_vs_new"),
                        ("TOTAL_new_vs_hist_32", df_t3["pair_type"] == "new_vs_hist"),
                        ("TOTAL_hist_vs_hist_4", df_t3["pair_type"] == "hist_vs_hist")]:
        s = df_t3[filt]
        t4_rows.append({
            "task": "ALL_4_TASKS", "slice": gname, "n_pairs": len(s),
            "n_sig_global95": int(s["sig_global95"].sum()),
            "n_sig_same_winner": int(s["sig_without_flip"].sum()),
            "n_rank_flip": int(s["rank_flip"].sum()),
            "n_clears_1pp_global95": int(s["clears_1pp_global95"].sum()),
            "max_abs_delta_pp": round(float(s["delta_pp"].abs().max()), 4),
            "gain_spread_pp": np.nan,
            "top1_F_to_T": "see_per_task",
        })
    df_t4 = pd.DataFrame(t4_rows)
    df_t4.to_csv(os.path.join(OUT_DIR, "table4_summary_by_task_and_group.csv"), index=False)

    # Save per-item prediction archive
    pred_p = os.path.join(OUT_DIR, "v11_7_predictions_all.npz")
    np.savez_compressed(pred_p, **pred_archive)

    # Build manifest & review ZIP
    manifest_in, manifest_ex, zip_list = [], [], []
    for sd in (os.path.join(ROOT, "scripts", "v11_7"), OUT_DIR):
        for dp, _, fns in os.walk(sd):
            if "checkpoints" in dp:
                continue
            for fn in sorted(fns):
                if fn.endswith(".zip"):
                    continue
                fp = os.path.join(dp, fn)
                rel = os.path.relpath(fp, ROOT).replace("\\", "/")
                rec = {"path": rel, "bytes": os.path.getsize(fp), "sha256": sha256_file(fp)}
                if fn.endswith((".npz", ".npy")):
                    manifest_ex.append(rec)
                else:
                    manifest_in.append(rec)
                    zip_list.append((fp, rel))
    man = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "boot_seed": BOOT_SEED,
        "task_child_seeds": task_seeds,
        "historical_anchor_repro_qc": anchor_checks,
        "included_in_zip": manifest_in,
        "excluded_large_local": manifest_ex,
    }
    man_p = os.path.join(OUT_DIR, "manifest_v11_7.json")
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    zip_list.append((man_p, "outputs/v11_7/manifest_v11_7.json"))

    zip_p = os.path.join(OUT_DIR, "V11.7_review_package.zip")
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp, rel in zip_list:
            zf.write(fp, arcname=rel)

    print("=== ANCHOR REPRO QC ===")
    print(pd.DataFrame(anchor_checks).to_string(index=False))
    print("\n=== TABLE 2: 24 TASK-MODEL CELLS ===")
    print(df_t2.to_string(index=False))
    print("\n=== TABLE 4: SUMMARY BY TASK & GROUP ===")
    print(df_t4[df_t4["slice"].isin(["ALL_15", "new_vs_new_6", "TOTAL_ALL_60", "TOTAL_new_vs_new_24", "TOTAL_new_vs_hist_32", "TOTAL_hist_vs_hist_4"])].to_string(index=False))
    print(f"\nDONE V11.7 STEP 2 in {time.perf_counter()-t0:.1f}s | ZIP={zip_p} ({os.path.getsize(zip_p)/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
