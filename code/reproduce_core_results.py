"""
Standalone, zero-hardcoded-path verification script reproducing all four core
quantitative results directly from the Zenodo prediction archives (.npz):
  1. Primary 420-pair exploratory audit (10 tasks; 10,000 crossed bootstrap replicates)
  2. Prespecified CLINC150 follow-up (invoking design116.py on CLINC150_input.npz)
  3. Contemporary 2024-2026 text encoder validation (60 pairs, 24 pure new-vs-new)
  4. MassiveIntent scale-exchange downstream user contrasts (7 user regimes)

Usage:
  python -B code/reproduce_core_results.py --zenodo-dir <path_to_zenodo_deposit> --out-dir <output_dir>
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import argparse
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

MTEB_8_TASKS = [
    "AmazonCounterfactualClassification",
    "Banking77Classification",
    "EmotionClassification",
    "ImdbClassification",
    "MTOPDomainClassification",
    "MassiveIntentClassification",
    "MassiveScenarioClassification",
    "TweetSentimentExtractionClassification",
]
TEXT_10_MODELS = [
    "bert_base", "contriever", "gtr_t5_base", "labse", "minilm_l12",
    "minilm_l6", "mpnet_base", "simcse_sup_bert", "simcse_unsup_bert", "specter",
]
VISION_6_MODELS = [
    "clip_b32", "convnext_small", "deit_b16", "dinov2_b14", "dinov2_s14", "siglip_b16",
]
CONTEMP_6_MODELS = [
    "bge_m3", "qwen3_emb_06b", "embeddinggemma_300m", "jina_v5_nano_clf", "mpnet_base", "gtr_t5_base",
]
CONTEMP_NEW = {"bge_m3", "qwen3_emb_06b", "embeddinggemma_300m", "jina_v5_nano_clf"}
CONTEMP_TASKS = ["Banking77", "MassiveIntent", "CLINC150", "Emotion"]


def reproduce_420_pairs(npz_dir: Path, out_dir: Path):
    print("\n[1/4] Reproducing Primary 420-Pair Simultaneous 95% Intervals (10,000 crossed bootstrap replicates)...")
    zt = np.load(npz_dir / "Primary_8MTEB_tuned_predictions.npz")
    zf = np.load(npz_dir / "Primary_8MTEB_fixed_and_CIFAR100_predictions.npz")
    cl = np.load(npz_dir / "CLINC150_input.npz")

    all_tasks = MTEB_8_TASKS + ["CIFAR100coarse", "CLINC150"]
    rows = []
    for k, t in enumerate(all_tasks):
        if t == "CLINC150":
            cl_names = list(cl["names"])
            ii = [cl_names.index(m) for m in TEXT_10_MODELS]
            y = cl["correct"][:, :, ii, :]  # (24, 2, 10, 4500)
            names = TEXT_10_MODELS
        elif t == "CIFAR100coarse":
            y = np.stack([zf["vis_fixed"], zf["vis_tune"]], axis=1)  # (24, 2, 6, 10000)
            names = VISION_6_MODELS
        else:
            j = MTEB_8_TASKS.index(t)
            y = np.stack([zf[f"y_fixed_{j}"], zt[f"y{j}"]], axis=1)  # (24, 2, 10, N)
            names = TEXT_10_MODELS

        E, _, M, N = y.shape
        ia, ib = np.triu_indices(M, 1)
        acc_F = y[:, 0].mean((0, 2)) * 100.0
        acc_T = y[:, 1].mean((0, 2)) * 100.0
        q = y[:, 1].astype("i1") - y[:, 0].astype("i1")
        theta = q.mean((0, 2)) * 100.0
        diff = theta[ia] - theta[ib]
        gF = acc_F[ia] - acc_F[ib]
        gT = acc_T[ia] - acc_T[ib]

        rng = np.random.default_rng(17350 + k)
        batch = 50
        vals = []
        mat = q.reshape(E * M, N).T.astype(np.float32, order="C")
        for _ in range(10000 // batch):
            w = rng.multinomial(E, np.ones(E) / E, size=batch)
            if t == "CLINC150":
                ix = np.argsort(cl["labels"]).reshape(150, 30)
                ind = ix[np.arange(150)[None, :, None], rng.integers(30, size=(batch, 150, 30))].reshape(batch, N)
            else:
                ind = rng.integers(N, size=(batch, N))
            cnt = np.bincount((ind + np.arange(batch)[:, None] * N).ravel(), minlength=batch * N).reshape(batch, N).astype("f")
            bs = (cnt @ mat).reshape(batch, E, M)
            vals.append(np.einsum("be,bem->bm", w, bs) * 100.0 / (E * N))
        draws = np.concatenate(vals)
        rad95, rad995 = np.quantile(np.ptp(draws - theta, axis=1), [0.95, 0.995])

        for l, (a, b) in enumerate(zip(ia, ib)):
            lo10, hi10 = diff[l] - rad995, diff[l] + rad995
            sig10 = bool((lo10 > 0) or (hi10 < 0))
            over1 = bool((lo10 > 1.0) or (hi10 < -1.0))
            flip = bool(np.sign(gF[l]) != np.sign(gT[l]))
            rows.append(dict(
                task=t, modelA=names[a], modelB=names[b],
                gF_pp=gF[l], gT_pp=gT[l], delta_pp=diff[l],
                lo_allpairs=diff[l] - rad95, hi_allpairs=diff[l] + rad95,
                lo_all10=lo10, hi_all10=hi10,
                changed_gap=sig10, lower_bound_over1=over1, changed_sign=flip,
                gap_without_sign=bool(sig10 and not flip),
                over1_without_sign=bool(over1 and not flip),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "reproduced_420_pairs.csv", index=False)
    n_sig = int(df["changed_gap"].sum())
    n_no_flip = int(df["gap_without_sign"].sum())
    n_over1 = int(df["lower_bound_over1"].sum())
    n_over1_nf = int(df["over1_without_sign"].sum())
    n_flip = int(df["changed_sign"].sum())
    print(f"  Total pairs: {len(df)} | Detectable gap shifts: {n_sig} ({n_no_flip} preserve winner)")
    print(f"  Clears >1 pp: {n_over1} ({n_over1_nf} preserve winner) | Point-estimate rank flips: {n_flip}")
    assert len(df) == 420 and n_sig == 107 and n_no_flip == 94 and n_over1 == 50 and n_over1_nf == 42 and n_flip == 29
    print("  [PASS] Exact match to manuscript (107/420, 94 preserve winner, 50 >1 pp, 29 flips)!")


def reproduce_clinc150(repo_root: Path, npz_dir: Path, out_dir: Path):
    import shutil
    print("\n[2/4] Reproducing Prespecified CLINC150 Follow-Up via design116.py...")
    design_py = repo_root / "code" / "clinc150_external" / "design116.py"
    cl_out = out_dir / "clinc150_design116_out"
    if cl_out.exists():
        shutil.rmtree(cl_out)
    subprocess.run([sys.executable, "-B", str(design_py), str(npz_dir / "CLINC150_input.npz"), str(cl_out)], check=True)
    df = pd.read_csv(cl_out / "primary.csv").set_index("contrast")
    j_row = df.loc["matched_minus_swapped"]
    df_row = df.loc["H_minus_P_fixed"]
    dt_row = df.loc["H_minus_P_tuned"]
    print(f"  CLINC150 primary: J={j_row['pp']:+.4f} [{j_row['lo95']:+.4f}, {j_row['hi95']:+.4f}] | dT={dt_row['pp']:+.4f} [{dt_row['lo97.5']:+.4f}, {dt_row['hi97.5']:+.4f}] | dF={df_row['pp']:+.4f} [{df_row['lo97.5']:+.4f}, {df_row['hi97.5']:+.4f}]")
    assert abs(j_row["pp"] - 0.159028) < 1e-5 and abs(dt_row["pp"] - 0.375000) < 1e-5 and abs(df_row["pp"] - 0.056944) < 1e-5
    print("  [PASS] Exact match to manuscript (J = +0.159 pp [0.071, 0.267])!")


def reproduce_contemporary(npz_dir: Path, out_dir: Path):
    print("\n[3/4] Reproducing Contemporary 2024-2026 Text Encoder Validation (60 pairs, BOOT_SEED=1170617)...")
    z = np.load(npz_dir / "Contemporary_2024_2026_predictions_all.npz")
    cl = np.load(npz_dir / "CLINC150_input.npz")
    rows = []
    for k, t in enumerate(CONTEMP_TASKS):
        cF = z[f"{t}__corr_F"]  # (24, 6, N)
        cT = z[f"{t}__corr_T"]
        E, M, N = cF.shape
        ia, ib = np.triu_indices(M, 1)
        accF = cF.mean((0, 2)) * 100.0
        accT = cT.mean((0, 2)) * 100.0
        q = cT.astype("i1") - cF.astype("i1")
        theta = q.mean((0, 2)) * 100.0
        diff = theta[ia] - theta[ib]
        gF = accF[ia] - accF[ib]
        gT = accT[ia] - accT[ib]

        rng = np.random.default_rng(1170617 + k)
        batch = 50
        vals = []
        mat = q.reshape(E * M, N).T.astype(np.float32, order="C")
        for _ in range(10000 // batch):
            w = rng.multinomial(E, np.ones(E) / E, size=batch)
            if t == "CLINC150":
                ix = np.argsort(cl["labels"]).reshape(150, 30)
                ind = ix[np.arange(150)[None, :, None], rng.integers(30, size=(batch, 150, 30))].reshape(batch, N)
            else:
                ind = rng.integers(N, size=(batch, N))
            cnt = np.bincount((ind + np.arange(batch)[:, None] * N).ravel(), minlength=batch * N).reshape(batch, N).astype("f")
            bs = (cnt @ mat).reshape(batch, E, M)
            vals.append(np.einsum("be,bem->bm", w, bs) * 100.0 / (E * N))
        draws = np.concatenate(vals)
        rad = float(np.quantile(np.ptp(draws - theta, axis=1), 0.9875))

        for l, (a, b) in enumerate(zip(ia, ib)):
            ma, mb = CONTEMP_6_MODELS[a], CONTEMP_6_MODELS[b]
            ptype = "new_vs_new" if (ma in CONTEMP_NEW and mb in CONTEMP_NEW) else ("hist_vs_hist" if (ma not in CONTEMP_NEW and mb not in CONTEMP_NEW) else "new_vs_hist")
            lo, hi = diff[l] - rad, diff[l] + rad
            rows.append(dict(
                task=t, pair_type=ptype, modelA=ma, modelB=mb,
                gF_pp=gF[l], gT_pp=gT[l], delta_pp=diff[l], simul95_lo=lo, simul95_hi=hi,
                sig_global95=bool((lo > 0) or (hi < 0)),
                clears_1pp=bool((lo > 1.0) or (hi < -1.0)),
                rank_flip=bool(np.sign(gF[l]) != np.sign(gT[l])),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "reproduced_contemporary_60.csv", index=False)
    nv = df[df["pair_type"] == "new_vs_new"]
    nojina = nv[(nv["modelA"] != "jina_v5_nano_clf") & (nv["modelB"] != "jina_v5_nano_clf")]
    print(f"  New-vs-new (24 pairs): detected={int(nv['sig_global95'].sum())}/24, >1pp={int(nv['clears_1pp'].sum())}/24, flips={int(nv['rank_flip'].sum())}/24")
    print(f"  Excluding Jina (12 pairs): detected={int(nojina['sig_global95'].sum())}/12, >1pp={int(nojina['clears_1pp'].sum())}/12")
    assert int(nv["sig_global95"].sum()) == 12 and int(nv["clears_1pp"].sum()) == 9 and int(nv["rank_flip"].sum()) == 0
    assert int(nojina["sig_global95"].sum()) == 5 and int(nojina["clears_1pp"].sum()) == 3
    print("  [PASS] Exact match to manuscript (12/24 detected, 0/24 flips, 5/12 excluding Jina)!")


def reproduce_massiveintent_users(npz_dir: Path, out_dir: Path):
    print("\n[4/4] Reproducing MassiveIntent Downstream User Direct Contrasts...")
    z = np.load(npz_dir / "MassiveIntent_scale_swap_user_corrs.npz")
    rows = []
    for k in z.files:
        arr = z[k]  # (24, 2, 2974): index 0 = MPNet (A), index 1 = SimCSE-Sup (B)
        accA = arr[:, 0].mean() * 100.0
        accB = arr[:, 1].mean() * 100.0
        rows.append(dict(regime=k, mpnet_pct=accA, simcse_sup_pct=accB, direct_A_minus_B_pp=accA - accB))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "reproduced_massiveintent_direct.csv", index=False)
    ut = df[df["regime"] == "R_full_U_tune"].iloc[0]["direct_A_minus_B_pp"]
    c01 = df[df["regime"] == "R_full_C0.1"].iloc[0]["direct_A_minus_B_pp"]
    print(f"  Full R direct A-B: Tuned={ut:+.2f} pp vs Fixed C=0.1={c01:+.2f} pp (opposite signs confirmed)")
    assert abs(ut - 4.700) < 0.01 and abs(c01 - (-4.057)) < 0.01
    print("  [PASS] Exact match to Extended Data Table 2!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo-dir", required=True, help="Directory containing predictions_npz/ from Zenodo archive")
    ap.add_argument("--out-dir", default="repro_out", help="Output directory for reproduced CSVs")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    zdir = Path(args.zenodo_dir)
    npz_dir = zdir / "predictions_npz" if (zdir / "predictions_npz").exists() else zdir
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reproduce_420_pairs(npz_dir, out_dir)
    reproduce_clinc150(repo_root, npz_dir, out_dir)
    reproduce_contemporary(npz_dir, out_dir)
    reproduce_massiveintent_users(npz_dir, out_dir)
    print("\nALL 4 CORE QUANTITATIVE REPRODUCTION CHECKS PASSED OUTSIDE PROJECT WORKSPACE!")


if __name__ == "__main__":
    main()
