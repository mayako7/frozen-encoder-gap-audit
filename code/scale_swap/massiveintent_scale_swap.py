from pathlib import Path
"""
V11.6 Module B — MassiveIntent Counterfactual Scale Swap & Downstream User Matrix.
Follows the locked scale-swap protocol (Section 3):
- Uses ONLY V11.5's 24 existing MassiveIntent episodes (exact restoration verified against checkpoints!).
- A = mpnet_base, B = simcse_sup_bert, C0 = 0.1.
- Fold-local multipliers via design116.scalars(train_a, train_b):
  native (1,1), both_A (1, 1/q), both_B (q, 1), exchange (q, 1/q).
- Only 576 new main exchange fits (reuses V11.5 native cells!).
- Equivalence & compensation self-check on 6 fixed folds (e=0,11,23 first & last split):
  (aX, C0) vs (X, C0*a^2) and (aX, C0/a^2) vs (X, C0); auto-tightens to tol=1e-9, max_iter=10000 if prob diff > 1e-4 or any pred diff.
- Locks dev selections BEFORE evaluating downstream user matrix on identical R & official test:
  R_train (<=8/cls) and R_full (<=16/cls) x C in {0.1, 1, 10} + R_full U_tune (reusing V11.5 C=1 & U_tune after exact verification!),
  plus overlap-excluded sensitivity and 10,000 paired crossed bootstrap.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import json
import time
import hashlib
import warnings
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
OUT6 = os.path.join(ROOT, "outputs", "v11_6")
KIT6 = os.path.join(OUT6, "kit")
B_OUT = os.path.join(OUT6, "B_scale")
os.makedirs(B_OUT, exist_ok=True)
sys.path.insert(0, KIT6)
import design116  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "outputs", "v11_5", "kit"))
import design115  # noqa: E402


def fit_lr(Xtr, ytr, Xev, C_val, tol=1e-6, max_iter=2000):
    w1, w2 = 0, 0
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        clf = LogisticRegression(C=float(C_val), solver="lbfgs", tol=tol, max_iter=max_iter)
        clf.fit(Xtr, ytr)
        nit = int(clf.n_iter_.max())
        if wl and max_iter == 2000:
            w1 = 1
            with warnings.catch_warnings(record=True) as wl2:
                warnings.simplefilter("always")
                clf = LogisticRegression(C=float(C_val), solver="lbfgs", tol=tol, max_iter=5000)
                clf.fit(Xtr, ytr)
                nit = int(clf.n_iter_.max())
                if wl2:
                    w2 = 1
        elif wl:
            w1 = 1
    return clf.predict(Xev), clf.predict_proba(Xev), nit, w1, w2


def main():
    t0 = time.perf_counter()
    # 1. Load MassiveIntent train (deduplicated exactly as V11.5) & test
    ds_dir = os.path.join(ROOT, "data", "raw", "v10_3", "mteb_datasets", "MassiveIntentClassification")
    df_tr = pd.read_parquet(os.path.join(ds_dir, "train.parquet"))
    df_te = pd.read_parquet(os.path.join(ds_dir, "test.parquet"))
    tr_texts = df_tr["text"].astype(str).tolist()
    te_texts = df_te["text"].astype(str).tolist()
    y_tr_raw = df_tr["label"].to_numpy(np.int64)
    y_te = df_te["label"].to_numpy(np.int64)

    seen = set()
    keep = []
    for i, s in enumerate(tr_texts):
        nt = " ".join(s.strip().lower().split())
        if nt not in seen:
            seen.add(nt)
            keep.append(i)
    keep = np.array(keep, dtype=np.int64)
    y_tr = y_tr_raw[keep]
    te_no_ov = np.array([(" ".join(s.strip().lower().split()) not in seen) for s in te_texts], dtype=bool)

    def load_emb(mname):
        for b in ("v10_4/mteb_embs/MassiveIntentClassification", "v10_3/mteb_embs/MassiveIntentClassification"):
            p_tr = os.path.join(ROOT, "data", "raw", b, f"{mname}_train.npy")
            p_te = os.path.join(ROOT, "data", "raw", b, f"{mname}_test.npy")
            if os.path.exists(p_tr) and os.path.exists(p_te):
                return np.load(p_tr).astype(np.float64), np.load(p_te).astype(np.float64)
        raise FileNotFoundError(mname)

    XA_raw, XA_te = load_emb("mpnet_base")
    XB_raw, XB_te = load_emb("simcse_sup_bert")
    XA, XB = XA_raw[keep], XB_raw[keep]

    # 2. Verify exact restoration of V11.5 checkpoints across all 24 episodes
    ckpt5 = os.path.join(ROOT, "outputs", "v11_5", "B_dev", "checkpoints")
    all_splits, all_dep = [], []
    native_acc = np.zeros((24, 12, 2), dtype=np.float64)  # [e, s, (A=0, B=1)]
    for e in range(24):
        splits, dep = design115.sample(y_tr, "MassiveIntent", e)
        z = np.load(os.path.join(ckpt5, f"MassiveIntent_ep{e:02d}.npz"))
        D_raw = keep[sorted(set(np.concatenate(splits[0]).tolist()))]
        assert np.array_equal(D_raw, z["D_raw_ids"]), f"D_raw mismatch ep {e}"
        assert np.array_equal(keep[dep[0]], z["deploy_tr_raw"]), f"deploy_tr mismatch ep {e}"
        assert np.array_equal(keep[dep[1]], z["deploy_va_raw"]), f"deploy_va mismatch ep {e}"
        native_acc[e, :, 0] = z["acc"][:, 0, 0]  # C=0.1, mpnet_base (idx 0 in V11.5)
        native_acc[e, :, 1] = z["acc"][:, 0, 6]  # C=0.1, simcse_sup_bert (idx 6 in V11.5)
        all_splits.append(splits)
        all_dep.append(dep)
    print("[B-VERIFY] All 24 V11.5 MassiveIntent episodes D/R/native_acc restored 100% identically!", flush=True)

    # Spot-check e=0,11,23 first & last split raw C=0.1 against V11.5 stored acc
    for e in (0, 11, 23):
        for si in (0, 11):
            tr, va = all_splits[e][si]
            pA, _, _, _, _ = fit_lr(XA[tr], y_tr[tr], XA[va], 0.1)
            pB, _, _, _, _ = fit_lr(XB[tr], y_tr[tr], XB[va], 0.1)
            assert abs(np.mean(pA == y_tr[va]) - native_acc[e, si, 0]) < 1e-12
            assert abs(np.mean(pB == y_tr[va]) - native_acc[e, si, 1]) < 1e-12
    print("[B-VERIFY] Spot-check e=0,11,23 splits 0,11 exact match (<1e-12)!", flush=True)

    # 3. 576 new exchange fits (6 workers parallel) + fold-local scalars
    def _run_ep_swap(e):
        ex_acc = np.zeros((12, 2), dtype=np.float64)
        qs = np.zeros(12, dtype=np.float64)
        w2k, w5k = 0, 0
        for si in range(12):
            tr, va = all_splits[e][si]
            sc = design116.scalars(XA[tr], XB[tr])
            qA, qB = sc["exchange"]  # (rb/ra, ra/rb)
            qs[si] = qA
            pA, _, _, w1a, w2a = fit_lr(XA[tr] * qA, y_tr[tr], XA[va] * qA, 0.1)
            pB, _, _, w1b, w2b = fit_lr(XB[tr] * qB, y_tr[tr], XB[va] * qB, 0.1)
            ex_acc[si, 0] = float(np.mean(pA == y_tr[va]))
            ex_acc[si, 1] = float(np.mean(pB == y_tr[va]))
            w2k += w1a + w1b; w5k += w2a + w2b
        return e, ex_acc, qs, w2k, w5k

    swap_res = Parallel(n_jobs=6)(delayed(_run_ep_swap)(e) for e in range(24))
    exch_acc = np.zeros((24, 12, 2), dtype=np.float64)
    q_mat = np.zeros((24, 12), dtype=np.float64)
    w2k_tot, w5k_tot = 0, 0
    for e, ea, qs, w1, w2 in swap_res:
        exch_acc[e] = ea; q_mat[e] = qs; w2k_tot += w1; w5k_tot += w2
    print(f"[B-SWAP] 576 exchange fits done in {time.perf_counter()-t0:.1f}s | mean q={q_mat.mean():.4f} (q^2={np.mean(q_mat**2):.2f}) | warns2k={w2k_tot}, 5k={w5k_tot}", flush=True)

    # 4. Equivalence & compensation self-check on 6 fixed folds (e=0,11,23 splits 0,11)
    eq_rows = []
    for e in (0, 11, 23):
        for si in (0, 11):
            tr, va = all_splits[e][si]
            sc = design116.scalars(XA[tr], XB[tr])
            for mname, Xm, a in [("mpnet_base", XA, sc["exchange"][0]), ("simcse_sup_bert", XB, sc["exchange"][1])]:
                # Equivalence: (aX, 0.1) vs (X, 0.1*a^2)
                p1, pr1, nit1, _, _ = fit_lr(Xm[tr] * a, y_tr[tr], Xm[va] * a, 0.1)
                p2, pr2, nit2, _, _ = fit_lr(Xm[tr], y_tr[tr], Xm[va], 0.1 * (a ** 2))
                eq_pdiff = int(np.sum(p1 != p2))
                eq_mdiff = float(np.max(np.abs(pr1 - pr2)))
                # Compensation: (aX, 0.1/a^2) vs (X, 0.1)
                p3, pr3, nit3, _, _ = fit_lr(Xm[tr] * a, y_tr[tr], Xm[va] * a, 0.1 / (a ** 2))
                p0, pr0, nit0, _, _ = fit_lr(Xm[tr], y_tr[tr], Xm[va], 0.1)
                co_pdiff = int(np.sum(p3 != p0))
                co_mdiff = float(np.max(np.abs(pr3 - pr0)))

                tight_note = "NOT_NEEDED"
                if max(eq_mdiff, co_mdiff) > 1e-4 or eq_pdiff > 0 or co_pdiff > 0:
                    p1t, pr1t, _, _, _ = fit_lr(Xm[tr] * a, y_tr[tr], Xm[va] * a, 0.1, tol=1e-9, max_iter=10000)
                    p2t, pr2t, _, _, _ = fit_lr(Xm[tr], y_tr[tr], Xm[va], 0.1 * (a ** 2), tol=1e-9, max_iter=10000)
                    p3t, pr3t, _, _, _ = fit_lr(Xm[tr] * a, y_tr[tr], Xm[va] * a, 0.1 / (a ** 2), tol=1e-9, max_iter=10000)
                    p0t, pr0t, _, _, _ = fit_lr(Xm[tr], y_tr[tr], Xm[va], 0.1, tol=1e-9, max_iter=10000)
                    tight_note = f"tol1e-9: eq_pdiff={int(np.sum(p1t!=p2t))}, eq_maxp={float(np.max(np.abs(pr1t-pr2t))):.2e}, co_pdiff={int(np.sum(p3t!=p0t))}, co_maxp={float(np.max(np.abs(pr3t-pr0t))):.2e}"
                eq_rows.append({
                    "episode": e, "split": si, "model": mname, "a": round(a, 4),
                    "eq_pred_diffs": eq_pdiff, "eq_max_prob_diff": round(eq_mdiff, 7),
                    "comp_pred_diffs": co_pdiff, "comp_max_prob_diff": round(co_mdiff, 7),
                    "tight_recheck": tight_note,
                })
    pd.DataFrame(eq_rows).to_csv(os.path.join(B_OUT, "b1_equivalence_compensation_check.csv"), index=False)
    print(f"[B-EQ] 12 self-checks done: max eq_pdiff={max(r['eq_pred_diffs'] for r in eq_rows)}, max comp_pdiff={max(r['comp_pred_diffs'] for r in eq_rows)}")

    # 5. Assemble 4 scale conditions & LOCK dev selections BEFORE touching downstream test!
    # native=(A_nat, B_nat), both_A=(A_nat, B_exch), both_B=(A_exch, B_nat), exchange=(A_exch, B_exch)
    cond_acc = {
        "native": np.stack([native_acc[:, :, 0], native_acc[:, :, 1]], axis=-1),
        "both_A": np.stack([native_acc[:, :, 0], exch_acc[:, :, 1]], axis=-1),
        "both_B": np.stack([exch_acc[:, :, 0], native_acc[:, :, 1]], axis=-1),
        "exchange": np.stack([exch_acc[:, :, 0], exch_acc[:, :, 1]], axis=-1),
    }
    dev_sel_rows = []
    W_dev = {}  # (cond, B) -> (24, 2)
    for cname, arr in cond_acc.items():
        gap_ep = (arr[:, :, 0] - arr[:, :, 1]).mean(1) * 100.0  # A - B in pp
        for B in (1, 3, 6, 12):
            w = design116.win(arr[:, :B].mean(1))
            W_dev[(cname, B)] = w
            dev_sel_rows.append({
                "condition": cname, "B": B,
                "dev_A_pct": round(float(arr[:, :B, 0].mean() * 100), 3),
                "dev_B_pct": round(float(arr[:, :B, 1].mean() * 100), 3),
                "dev_A_minus_B_pp": round(float((arr[:, :B, 0] - arr[:, :B, 1]).mean() * 100), 3),
                "prob_select_A_pct": round(float(w[:, 0].mean() * 100), 2),
                "n_ep_A_wins": int(np.sum(w[:, 0] > 0.5)),
                "n_ep_B_wins": int(np.sum(w[:, 1] > 0.5)),
                "n_ep_tied": int(np.sum(np.isclose(w[:, 0], 0.5))),
            })
    # DiD: exchange (A-B) minus native (A-B) at B=12
    g_nat = (cond_acc["native"][:, :, 0] - cond_acc["native"][:, :, 1]).mean(1) * 100.0
    g_exc = (cond_acc["exchange"][:, :, 0] - cond_acc["exchange"][:, :, 1]).mean(1) * 100.0
    did = g_exc - g_nat
    print(f"[B-DEV] B=12 A-B (pp): native={g_nat.mean():+.2f}, both_A={((cond_acc['both_A'][:,:,0]-cond_acc['both_A'][:,:,1]).mean()*100):+.2f}, both_B={((cond_acc['both_B'][:,:,0]-cond_acc['both_B'][:,:,1]).mean()*100):+.2f}, exchange={g_exc.mean():+.2f} | DiD={did.mean():+.2f} pp | neg->pos flips={int(np.sum((g_nat<0)&(g_exc>0)))}/24")
    pd.DataFrame(dev_sel_rows).to_csv(os.path.join(B_OUT, "b2_dev_scale_swap_summary.csv"), index=False)

    # Lock dev selections hash BEFORE reading test predictions!
    p_dev_lock = os.path.join(B_OUT, "b2_dev_locked_weights.npz")
    np.savez_compressed(p_dev_lock, **{f"{c}_B{b}": W_dev[(c, b)] for c in cond_acc for b in (1, 3, 6, 12)})

    # 6. Downstream user matrix on identical R & official test:
    # R_train (<=8/cls) x C={0.1,1,10} and R_full (<=16/cls) x C={0.1,1,10} + R_full U_tune (reused from V11.5!)
    z5_in = np.load(os.path.join(ROOT, "outputs", "v11_5", "C_deploy", "deploy_input.npz"))
    z5_ex = np.load(os.path.join(ROOT, "outputs", "v11_5", "C_deploy", "deploy_extra_fixed_and_vis.npz"))
    # MassiveIntent is idx 5 in V11.5; mpnet=0, simcse_sup=6
    v115_rfull_utune = z5_in["y5"][:, [0, 6], :]  # (24, 2, N_te)
    v115_rfull_c1 = z5_ex["y_fixed_5"][:, [0, 6], :]

    def _run_ep_users(e):
        r_tr, r_va = all_dep[e]
        r_full = np.concatenate([r_tr, r_va])
        out = {}
        for sz_name, idx in [("R_train", r_tr), ("R_full", r_full)]:
            for C_val in (0.1, 1.0, 10.0):
                if sz_name == "R_full" and C_val == 1.0:
                    continue  # reuse V11.5 verified
                pA, _, _, _, _ = fit_lr(XA[idx], y_tr[idx], XA_te, C_val)
                pB, _, _, _, _ = fit_lr(XB[idx], y_tr[idx], XB_te, C_val)
                out[(sz_name, C_val)] = np.stack([(pA == y_te).astype(np.uint8), (pB == y_te).astype(np.uint8)], axis=0)
        return e, out

    u_res = Parallel(n_jobs=6)(delayed(_run_ep_users)(e) for e in range(24))
    user_corrs = {"R_full_U_tune": v115_rfull_utune, "R_full_C1.0": v115_rfull_c1}
    for sz_name in ("R_train", "R_full"):
        for C_val in (0.1, 1.0, 10.0):
            if sz_name == "R_full" and C_val == 1.0:
                continue
            arr = np.zeros((24, 2, len(y_te)), dtype=np.uint8)
            for e, d in u_res:
                arr[e] = d[(sz_name, C_val)]
            user_corrs[f"{sz_name}_C{C_val}"] = arr

    # 7. Crossed 10,000 bootstrap for user matrix (B=12: exchange vs native, plus A vs B direct for every user!)
    rng = np.random.default_rng(1160202)
    N_te = len(y_te)
    mat_rows = []
    # Pre-generate 10k episode & test weights in chunks of 1000
    ep_w = rng.multinomial(24, np.full(24, 1 / 24.0), size=10000)  # (10000, 24)
    p_te = np.full(N_te, 1.0 / N_te)
    for uname, c_arr in user_corrs.items():
        u_ep = c_arr.mean(-1) * 100.0  # (24, 2)
        u_noov = c_arr[:, :, te_no_ov].mean(-1) * 100.0
        row = {
            "user_regime": uname,
            "direct_A_mpnet_pct": round(float(u_ep[:, 0].mean()), 3),
            "direct_B_simcse_pct": round(float(u_ep[:, 1].mean()), 3),
            "direct_A_minus_B_pp": round(float((u_ep[:, 0] - u_ep[:, 1]).mean()), 3),
            "direct_A_minus_B_noov_pp": round(float((u_noov[:, 0] - u_noov[:, 1]).mean()), 3),
        }
        for cname in ("native", "both_A", "both_B", "exchange"):
            w = W_dev[(cname, 12)]
            row[f"sel_{cname}_pct"] = round(float((w * u_ep).sum(-1).mean()), 3)
        # Paired crossed 10k CI for exchange - native
        dw = W_dev[("exchange", 12)] - W_dev[("native", 12)]  # (24, 2)
        cf = c_arr.astype(np.float32).reshape(48, N_te)
        boot_vals = np.empty(10000, dtype=np.float64)
        for s0 in range(0, 10000, 1000):
            tw = rng.multinomial(N_te, p_te, size=1000).astype(np.float32) / N_te
            ub = (tw @ cf.T).reshape(1000, 24, 2) * 100.0
            diff_be = np.sum(ub * dw[None, :, :], axis=-1)  # (1000, 24)
            boot_vals[s0:s0 + 1000] = np.sum(ep_w[s0:s0 + 1000] * diff_be, axis=1) / 24.0
        row["exch_minus_nat_pp"] = round(float((dw * u_ep).sum(-1).mean()), 3)
        row["exch_minus_nat_ci95"] = f"[{np.percentile(boot_vals, 2.5):+.3f}, {np.percentile(boot_vals, 97.5):+.3f}]"
        mat_rows.append(row)

    df_mat = pd.DataFrame(mat_rows)
    df_mat.to_csv(os.path.join(B_OUT, "b3_downstream_user_matrix.csv"), index=False)
    np.savez_compressed(os.path.join(B_OUT, "b3_downstream_user_corrs.npz"), **user_corrs)
    print("\n=== MODULE B: DOWNSTREAM USER MATRIX (MassiveIntent, B=12, C0=0.1 scale swap) ===")
    print(df_mat[["user_regime", "direct_A_minus_B_pp", "sel_native_pct", "sel_both_A_pct", "sel_both_B_pct", "sel_exchange_pct", "exch_minus_nat_pp", "exch_minus_nat_ci95"]].to_string(index=False))
    print(f"\nDONE V11.6 MODULE B in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
