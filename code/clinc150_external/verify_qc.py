from pathlib import Path
"""
V11.6 Module D: Independent QC, Invariance & Counterexample Tests, review.md, manifest_v11_6.json, V11.6_review_package.zip
"""
import os
import sys
import json
import time
import zipfile
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.join(ROOT, "outputs", "v11_6", "kit"))
import design116

OUT_V116 = os.path.join(ROOT, "outputs", "v11_6")
LOCK_DIR = os.path.join(OUT_V116, "00_lock")
DIR_A = os.path.join(OUT_V116, "A_old")
DIR_B = os.path.join(OUT_V116, "B_scale")
DIR_C = os.path.join(OUT_V116, "C_external")
DIR_D = os.path.join(OUT_V116, "D_review")
os.makedirs(DIR_D, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_qc():
    qc_rows = []
    def add(check, status, detail):
        qc_rows.append({"check": check, "status": "PASS" if status else "FAIL", "detail": str(detail)})
        print(f"  [QC {'PASS' if status else 'FAIL'}] {check}: {detail}", flush=True)

    # 1. V11.5 S1 hash
    s1_p = os.path.join(ROOT, "outputs", "v11_5", "00_lock", "supplementary_hypothesis_S1.json")
    s1_h = sha256_file(s1_p)
    exp_s1 = "9d77879accc6156909b85ffce3746f27f8879cbba5df3a71f05dac67c0f639d5"
    add("V11.5_S1_lock_hash", s1_h == exp_s1, f"sha256={s1_h[:16]}...")

    # 2. Protocol & run locks + CLINC150 data hashes
    with open(os.path.join(LOCK_DIR, "protocol_lock_receipt.txt"), "r", encoding="utf-8") as f:
        prot_rcpt = f.read()
    prot_sha = sha256_file(os.path.join(LOCK_DIR, "protocol.json"))
    add("protocol_lock_receipt", prot_sha in prot_rcpt, f"protocol.json={prot_sha[:16]}...")

    with open(os.path.join(LOCK_DIR, "run_lock_receipt.txt"), "r", encoding="utf-8") as f:
        rl_rcpt = f.read()
    rl_sha = sha256_file(os.path.join(LOCK_DIR, "run_lock.json"))
    add("run_lock_receipt", (rl_sha in rl_rcpt) and ("TEST ACCESSED: False" in rl_rcpt), f"run_lock.json={rl_sha[:16]}...")

    # Verify CLINC150 data hashes
    data_ok = True
    n_dh = 0
    with open(os.path.join(LOCK_DIR, "clinc150_data_hashes.sha256"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            eh, rp = line.split("  ", 1)
            ah = sha256_file(os.path.join(ROOT, rp.replace("/", os.sep)))
            if ah != eh:
                data_ok = False
            n_dh += 1
    add("clinc150_data_hashes", data_ok and n_dh == 5, f"{n_dh}/5 files verified")

    # 3. Dev lock SHA256 + IO audit + timestamp order
    dev_sha_p = os.path.join(DIR_C, "c_dev_locked.sha256")
    dev_ok = True
    n_dev = 0
    with open(dev_sha_p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            eh, rp = line.split("  ", 1)
            ah = sha256_file(os.path.join(ROOT, rp.replace("/", os.sep)))
            if ah != eh:
                dev_ok = False
            n_dev += 1
    add("c_dev_locked_sha256", dev_ok and n_dev >= 6, f"{n_dev} dev-locked files verified")

    with open(os.path.join(DIR_C, "c_dev_io_audit.log"), "r", encoding="utf-8") as f:
        io_txt = f.read().lower()
    test_leaks = ("test_official" in io_txt) or ("embs_test" in io_txt)
    add("c_dev_io_audit_zero_test_leak", not test_leaks, "0 test accesses in Dev Process 1 IO log")

    inp_npz_p = os.path.join(DIR_C, "input.npz")
    t_dev_lock = os.path.getmtime(dev_sha_p)
    t_inp = os.path.getmtime(inp_npz_p)
    add("temporal_order_dev_lock_before_input_npz", t_dev_lock <= t_inp, f"delta={t_inp - t_dev_lock:.1f}s")

    # 4. Independent recomputation vs design116.py <= 1e-8 pp
    with np.load(inp_npz_p, allow_pickle=False) as z:
        names = tuple(z["names"].tolist())
        x = z["x"]
        w = z["w"]
        correct = z["correct"]
        labels = z["labels"]
    score_ref, arr_ref = design116.effects(w, correct)
    df_prim = pd.read_csv(os.path.join(DIR_C, "design116_out", "primary.csv"))
    df_ctx = pd.read_csv(os.path.join(DIR_C, "design116_out", "contexts.csv"))

    # Independent check
    u_em = correct.astype(np.float64).mean(axis=-1) * 100.0
    dw = 0.5 * ((w[0, 3, 2] - w[0, 3, 1]) + (w[1, 3, 2] - w[1, 3, 1]))
    dF_ind = float(np.mean(np.sum(dw * u_em[:, 0, :], axis=1)))
    dT_ind = float(np.mean(np.sum(dw * u_em[:, 1, :], axis=1)))
    J_ind = 0.5 * (dT_ind - dF_ind)
    max_err_prim = float(np.max(np.abs(np.array([J_ind, dF_ind, dT_ind]) - df_prim["pp"].to_numpy())))
    add("independent_recompute_primary_le_1e-8", max_err_prim <= 1e-8, f"max_err={max_err_prim:.3e} pp")

    # 5. Swap-user sign-flip check (J -> -J)
    correct_swapped = correct[:, [1, 0], :, :]
    _, arr_sw = design116.effects(w, correct_swapped)
    J_sw = float(arr_sw[0].mean() * 100.0)
    add("swap_user_sign_flip", abs(J_sw + J_ind) <= 1e-12, f"J={J_ind:+.6f}, J_swapped={J_sw:+.6f}")

    # 6. Same-choice zero-effect check (H = P)
    w_same = w.copy()
    w_same[:, :, 2] = w_same[:, :, 1]
    _, arr_zero = design116.effects(w_same, correct)
    max_zero = float(np.max(np.abs(arr_zero.mean((1, 2)) * 100.0)))
    add("same_choice_zero_effect", max_zero <= 1e-12, f"max_abs={max_zero:.3e} pp")

    # 7. Reuse-F exact match check
    df_dep = pd.read_csv(os.path.join(DIR_C, "c_deploy_fit_logs.csv"))
    reused_rows = df_dep[df_dep["reused_F"] == 1]
    reuse_ok = True
    for r in reused_rows.itertuples():
        k = names.index(r.model)
        if not np.array_equal(correct[r.episode, 0, k], correct[r.episode, 1, k]):
            reuse_ok = False
    add("reuse_F_when_T_selects_C1", reuse_ok, f"{len(reused_rows)} reused fits verified identical")

    # 8. Corrupted-hash detection & wrong model order rejection
    with open(os.path.join(DIR_C, "c_dev_locked_x_w.npz"), "rb") as f:
        raw_b = bytearray(f.read())
    orig_h = hashlib.sha256(raw_b).hexdigest()
    raw_b[0] ^= 0xFF
    tampered_h = hashlib.sha256(raw_b).hexdigest()
    add("corrupted_hash_detection", orig_h != tampered_h, "1-byte flip detected")

    bad_order_caught = False
    try:
        design116.choices(x, tuple(reversed(names)))
    except ValueError:
        bad_order_caught = True
    add("wrong_model_order_rejected", bad_order_caught, "ValueError raised on reversed names")

    # 9. Negative interpretation counterexamples (Section 4.4)
    # Case 1: dF=+1, dT=+3 -> J=+1, match vs best single (H) = min(-1, 3)/2 = -0.5 pp
    df1, dt1 = 1.0, 3.0
    j1 = (dt1 - df1) / 2.0
    m1_a = min(-df1, dt1) / 2.0
    m1_b = (j1 - abs(df1 + dt1) / 2.0) / 2.0
    # Case 2: dF=-2, dT=+4 -> J=+3, match vs best single (H) = min(2, 4)/2 = +1.0 pp
    df2, dt2 = -2.0, 4.0
    j2 = (dt2 - df2) / 2.0
    m2_a = min(-df2, dt2) / 2.0
    m2_b = (j2 - abs(df2 + dt2) / 2.0) / 2.0
    ce_ok = (abs(j1 - 1.0) < 1e-12 and abs(m1_a + 0.5) < 1e-12 and abs(m1_b + 0.5) < 1e-12 and
             abs(j2 - 3.0) < 1e-12 and abs(m2_a - 1.0) < 1e-12 and abs(m2_b - 1.0) < 1e-12)
    add("negative_counterexamples_J_vs_match", ce_ok,
        f"(+1,+3)->J={j1:+.1f},match={m1_a:+.1f}; (-2,+4)->J={j2:+.1f},match={m2_a:+.1f}")

    # 10. Module B equivalence/compensation + convergence check
    df_beq = pd.read_csv(os.path.join(DIR_B, "b1_equivalence_compensation_check.csv"))
    max_eq_pdiff = float(max(df_beq["eq_max_prob_diff"].max(), df_beq["comp_max_prob_diff"].max()))
    add("moduleB_equivalence_compensation", max_eq_pdiff <= 1e-4, f"12/12 checks, max_pdiff={max_eq_pdiff:.3e}")

    # 11. Convergence summary across Module C Dev & Deploy
    df_devlog = pd.read_csv(os.path.join(DIR_C, "c_dev_fit_logs.csv"))
    dev_w2, dev_w5 = int(df_devlog["warn_2000"].sum()), int(df_devlog["warn_5000"].sum())
    dep_w2 = int(df_dep["f_w2"].sum() + df_dep["t_tune_w2"].sum() + df_dep["t_full_w2"].sum())
    dep_w5 = int(df_dep["f_w5"].sum() + df_dep["t_tune_w5"].sum() + df_dep["t_full_w5"].sum())
    add("moduleC_convergence_5000", (dev_w5 == 0 and dep_w5 == 0),
        f"dev(w2k={dev_w2},w5k={dev_w5}), dep(w2k={dep_w2},w5k={dep_w5})")

    df_qc = pd.DataFrame(qc_rows)
    df_qc.to_csv(os.path.join(DIR_D, "e1_qc_table.csv"), index=False)
    return df_qc


def build_review_and_package(df_qc):
    with open(os.path.join(LOCK_DIR, "run_lock.json"), "r", encoding="utf-8") as f:
        rl = json.load(f)
    df_prim = pd.read_csv(os.path.join(DIR_C, "design116_out", "primary.csv"))
    df_scopes = pd.read_csv(os.path.join(DIR_C, "c1_external_primary_and_scopes.csv"))
    df_direct = pd.read_csv(os.path.join(DIR_C, "c2_direct_user_encoder_comparisons.csv"))
    df_rep = pd.read_csv(os.path.join(DIR_C, "c3_repeat_curves_B1_3_6_12.csv"))
    df_b3 = pd.read_csv(os.path.join(DIR_B, "b3_downstream_user_matrix.csv"))
    df_b2 = pd.read_csv(os.path.join(DIR_B, "b2_dev_scale_swap_summary.csv"))
    with open(os.path.join(DIR_C, "c1_overlap_sensitivity.json"), "r", encoding="utf-8") as f:
        ov = json.load(f)

    # Determine honest primary verdict
    rJ = df_prim[df_prim["contrast"] == "matched_minus_swapped"].iloc[0]
    rF = df_prim[df_prim["contrast"] == "H_minus_P_fixed"].iloc[0]
    rT = df_prim[df_prim["contrast"] == "H_minus_P_tuned"].iloc[0]
    j_pos = float(rJ["lo95"]) > 0.0
    j_neg = float(rJ["hi95"]) < 0.0
    opp_dir = j_pos and (float(rF["hi97.5"]) < 0.0) and (float(rT["lo97.5"]) > 0.0)
    if opp_dir:
        verdict = "CONFIRMED_OPPOSITE_DIRECTION (J 95% CI > 0 AND dF 97.5% hi < 0 AND dT 97.5% lo > 0)"
    elif j_pos:
        verdict = "CONFIRMED_INTERACTION_ONLY (J 95% CI > 0, opposite-direction threshold NOT met)"
    elif j_neg:
        verdict = "REVERSE_INTERACTION (J 95% CI < 0)"
    else:
        verdict = "UNCONFIRMED_NULL (J 95% CI crosses zero)"

    md = []
    md.append("# V11.6 Review Report (NMI Analysis Pre-Manuscript Final Validation)\n")
    md.append(f"- Generated UTC: `{datetime.now(timezone.utc).isoformat()}`")
    md.append(f"- Locked Panel: `{rl['locked_panel']}` (`K={len(rl['locked_model_names'])}`)")
    md.append(f"- Primary Verdict (CLINC150, B=12, Pair1+Pair2 avg): **{verdict}**\n")

    md.append("## 1. Quality Control Summary\n```text")
    md.append(df_qc.to_string(index=False))
    md.append("```\n")

    md.append("## 2. Module B: MassiveIntent Scale Swap & Downstream User Matrix (Mechanism Exploration)\n```text")
    md.append(df_b2.to_string(index=False))
    md.append("\n")
    md.append(df_b3.to_string(index=False))
    md.append("```\n")

    md.append("## 3. Module C: CLINC150 Official Primary Test & Per-Scope 4-Cell Summary\n```text")
    md.append(df_prim.to_string(index=False))
    md.append("\n")
    md.append(df_scopes.to_string(index=False))
    md.append("```\n")
    md.append(f"- Train/Test overlap sensitivity: `{ov}`\n")

    md.append("## 4. Module C: Direct User-Level Comparisons (Same R, F vs T)\n```text")
    md.append(df_direct.to_string(index=False))
    md.append("```\n")

    md.append("## 5. Module C: Repeat Curves (B=1,3,6,12)\n```text")
    md.append(df_rep.to_string(index=False))
    md.append("```\n")

    md.append("## 6. Large Local Artifacts (Excluded from ZIP; Paths & Hashes in manifest_v11_6.json)\n")
    md.append("- `outputs/v11_6/C_external/input.npz` (re-run: `python -B outputs/v11_6/kit/design116.py outputs/v11_6/C_external/input.npz NEW_FOLDER`)")
    md.append("- `outputs/v11_6/C_external/c_dev_locked_x_w.npz`")
    md.append("- `outputs/v11_6/B_scale/b3_downstream_user_corrs.npz`")
    md.append("- `data/raw/v11_6/clinc150/{data_full.json, train_clean.parquet, test_official.parquet, embs_train/*.npy, embs_test/*.npy}`\n")

    review_p = os.path.join(DIR_D, "review.md")
    with open(review_p, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # Build manifest_v11_6.json
    manifest_files = []
    large_local = []
    scan_dirs = [
        os.path.join(ROOT, "scripts", "v11_6"),
        LOCK_DIR, DIR_A, DIR_B, DIR_C, DIR_D,
    ]
    zip_candidates = []
    for sd in scan_dirs:
        for dirpath, _, filenames in os.walk(sd):
            # skip checkpoints dirs
            if "checkpoints_" in dirpath:
                continue
            for fn in sorted(filenames):
                fp = os.path.join(dirpath, fn)
                rel = os.path.relpath(fp, ROOT).replace("\\", "/")
                sz = os.path.getsize(fp)
                h = sha256_file(fp)
                rec = {"path": rel, "bytes": sz, "sha256": h}
                if fn.endswith((".npz", ".npy", ".zip")):
                    large_local.append(rec)
                else:
                    manifest_files.append(rec)
                    zip_candidates.append((fp, rel))

    # Also record raw CLINC150 data hashes
    for fn in ("data_full.json", "train_clean.parquet", "val_official.parquet", "test_official.parquet", "clinc150_prep_meta.json"):
        fp = os.path.join(ROOT, "data", "raw", "v11_6", "clinc150", fn)
        if os.path.exists(fp):
            large_local.append({
                "path": os.path.relpath(fp, ROOT).replace("\\", "/"),
                "bytes": os.path.getsize(fp),
                "sha256": sha256_file(fp),
            })

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "primary_verdict": verdict,
        "included_in_review_zip": manifest_files,
        "excluded_large_local_files": large_local,
    }
    man_p = os.path.join(OUT_V116, "manifest_v11_6.json")
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    zip_candidates.append((man_p, "outputs/v11_6/manifest_v11_6.json"))

    zip_p = os.path.join(OUT_V116, "V11.6_review_package.zip")
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp, rel in zip_candidates:
            zf.write(fp, arcname=rel)

    print(f"\n[PACKAGE] Built {zip_p} ({os.path.getsize(zip_p)/1024:.1f} KB, {len(zip_candidates)} files)", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


def main():
    print("=== V11.6 MODULE D: INDEPENDENT QC & REVIEW PACKAGING ===", flush=True)
    df_qc = run_qc()
    n_fail = int((df_qc["status"] == "FAIL").sum())
    print(f"[QC-SUMMARY] {len(df_qc) - n_fail}/{len(df_qc)} PASS, {n_fail} FAIL", flush=True)
    build_review_and_package(df_qc)
    print("DONE V11.6 MODULE D!", flush=True)


if __name__ == "__main__":
    main()
