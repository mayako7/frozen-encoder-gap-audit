from pathlib import Path
"""
V11.6 Module C - Step 2d: Strict Deploy Process 2 (CLINC150) + Independent Recomputer & Secondary Analyses
- Verifies c_dev_locked.sha256 BEFORE touching test data.
- Extracts CLINC150 test_official.parquet embeddings on GPU (only for locked panel models).
- Runs 24 episodes x K models independent deployment on R (User F: fixed C=1 on R_full;
  User T: tune USER_C on R_tr/R_va [ties -> smaller C], refit R_full reusing F when C==1.0).
- Builds input.npz and invokes official `python -B design116.py input.npz design116_out`.
- Runs completely independent recomputer (<=1e-8 pp vs design116.py), plus:
  * match_vs_best_single (both direct 4-cell and formula check)
  * per-scope (pair1, pair2, S1_pair, panel) full 4-cell & secondary stats
  * direct user-level encoder comparisons on same R (F vs T)
  * repeat curves B=1,3,6,12 and B12-B1 paired crossed bootstrap (plus S1 C=1 vs 0.1 prefix & exhaustive subsets)
  * train/test normalized-text overlap-removed sensitivity
  * Banking77 C=10 vs C=1 repeat curve from V11.5 read-only cache
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import json
import time
import shutil
import hashlib
import warnings
import subprocess
from itertools import combinations
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
CLINC_DIR = os.path.join(ROOT, "data", "raw", "v11_6", "clinc150")
EMB_TR_DIR = os.path.join(CLINC_DIR, "embs_train")
EMB_TE_DIR = os.path.join(CLINC_DIR, "embs_test")
LOCK_DIR = os.path.join(ROOT, "outputs", "v11_6", "00_lock")
OUT_C = os.path.join(ROOT, "outputs", "v11_6", "C_external")
CKPT_DEP = os.path.join(OUT_C, "checkpoints_deploy")
os.makedirs(EMB_TE_DIR, exist_ok=True)
os.makedirs(CKPT_DEP, exist_ok=True)

MS_OLD = os.path.join(ROOT, "data", "raw", "v10_2", "ms_models")
MS_NEW = os.path.join(ROOT, "data", "raw", "v10_4", "ms_models")
MODEL_SPECS = {
    "simcse_unsup_bert": (MS_NEW, "pooler_raw"),
    "labse":             (MS_NEW, "cls_dense_tanh_l2"),
    "contriever":        (MS_NEW, "mean_raw"),
    "gtr_t5_base":       (MS_NEW, "t5_mean_dense_l2"),
    "simcse_sup_bert":   (MS_NEW, "pooler_raw"),
    "mpnet_base":        (MS_OLD, "mean_l2"),
    "minilm_l6":         (MS_OLD, "mean_l2"),
    "minilm_l12":        (MS_NEW, "mean_l2"),
    "bert_base":         (MS_OLD, "mean_raw"),
    "specter":           (MS_NEW, "cls_raw"),
}

USER_C = (0.01, 0.1, 1.0, 10.0, 100.0)
DEV_C = (0.1, 1.0, 10.0)
BUDGETS = (1, 3, 6, 12)
PAIRS = ((0, 1), (2, 3), (4, 5))
N_WORKERS = 6
BOOT_SEED = 1160617
BOOT_REPS = 10000


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dev_lock():
    sha_path = os.path.join(OUT_C, "c_dev_locked.sha256")
    assert os.path.exists(sha_path), f"Missing dev lock file: {sha_path}"
    checked = 0
    with open(sha_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            exp_hash, rel_p = line.split("  ", 1)
            full_p = os.path.join(ROOT, rel_p.replace("/", os.sep))
            act_hash = sha256_file(full_p)
            assert act_hash == exp_hash, f"HASH MISMATCH for {rel_p}: expected {exp_hash}, got {act_hash}"
            checked += 1
    assert checked >= 6, f"Expected >=6 locked files, checked {checked}"
    print(f"[LOCK-VERIFY] PASS: all {checked} dev-locked files match SHA256!", flush=True)


def extract_test_embeddings(names):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel, T5EncoderModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df_te = pd.read_parquet(os.path.join(CLINC_DIR, "test_official.parquet"))
    texts_te = df_te["text"].astype(str).tolist()
    assert len(texts_te) == 4500

    for mname in names:
        out_path = os.path.join(EMB_TE_DIR, f"{mname}_test.npy")
        if os.path.exists(out_path):
            arr = np.load(out_path)
            assert arr.shape[0] == 4500
            continue
        ms_base, pooling = MODEL_SPECS[mname]
        mdir = os.path.join(ms_base, mname)
        tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
        if pooling.startswith("t5_"):
            mod = T5EncoderModel.from_pretrained(mdir, local_files_only=True).to(device).eval()
        else:
            mod = AutoModel.from_pretrained(mdir, local_files_only=True).to(device).eval()
        dense_w, dense_b = None, None
        dense_bin = os.path.join(mdir, "2_Dense", "pytorch_model.bin")
        if os.path.exists(dense_bin) and ("dense" in pooling):
            sd = torch.load(dense_bin, map_location=device, weights_only=True)
            dense_w = sd["linear.weight"].float().to(device)
            dense_b = sd["linear.bias"].float().to(device) if "linear.bias" in sd else None

        @torch.no_grad()
        def encode(texts, bs=32):
            vecs = []
            for i in range(0, len(texts), bs):
                inp = tok(texts[i:i+bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = mod(**inp)
                        if pooling == "pooler_raw":
                            emb = out.pooler_output.float() if (hasattr(out, "pooler_output") and out.pooler_output is not None) else out.last_hidden_state[:, 0].float()
                        elif pooling == "cls_raw":
                            emb = out.last_hidden_state[:, 0].float()
                        elif pooling == "cls_dense_tanh_l2":
                            h = out.last_hidden_state[:, 0].float()
                            emb = torch.tanh(F.linear(h, dense_w, dense_b)) if dense_w is not None else out.pooler_output.float()
                            emb = F.normalize(emb, p=2, dim=1)
                        elif pooling == "t5_mean_dense_l2":
                            mask = inp["attention_mask"].unsqueeze(-1).float()
                            h = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                            emb = F.linear(h, dense_w, dense_b) if dense_w is not None else h
                            emb = F.normalize(emb, p=2, dim=1)
                        else:
                            mask = inp["attention_mask"].unsqueeze(-1).float()
                            emb = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                            if pooling == "mean_l2":
                                emb = F.normalize(emb, p=2, dim=1)
                else:
                    out = mod(**inp)
                    if pooling == "pooler_raw":
                        emb = out.pooler_output.float() if (hasattr(out, "pooler_output") and out.pooler_output is not None) else out.last_hidden_state[:, 0].float()
                    elif pooling == "cls_raw":
                        emb = out.last_hidden_state[:, 0].float()
                    elif pooling == "cls_dense_tanh_l2":
                        h = out.last_hidden_state[:, 0].float()
                        emb = torch.tanh(F.linear(h, dense_w, dense_b)) if dense_w is not None else out.pooler_output.float()
                        emb = F.normalize(emb, p=2, dim=1)
                    elif pooling == "t5_mean_dense_l2":
                        mask = inp["attention_mask"].unsqueeze(-1).float()
                        h = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                        emb = F.linear(h, dense_w, dense_b) if dense_w is not None else h
                        emb = F.normalize(emb, p=2, dim=1)
                    else:
                        mask = inp["attention_mask"].unsqueeze(-1).float()
                        emb = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                        if pooling == "mean_l2":
                            emb = F.normalize(emb, p=2, dim=1)
                vecs.append(emb.cpu().numpy().astype(np.float32))
            return np.vstack(vecs)

        t0 = time.perf_counter()
        Xte = encode(texts_te, bs=32)
        assert Xte.shape[0] == 4500 and np.isfinite(Xte).all()
        np.save(out_path, Xte)
        del mod
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"  [TEST-EMB] {mname:18s} shape={Xte.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)


def _fit_lr(Xtr, ytr, C):
    tw0 = time.perf_counter()
    tc0 = time.process_time()
    w2, w5 = 0, 0
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = LogisticRegression(
            C=float(C), penalty="l2", solver="lbfgs",
            fit_intercept=True, tol=1e-6, max_iter=2000,
        )
        clf.fit(Xtr, ytr)
        if any(issubclass(x.category, ConvergenceWarning) for x in rec):
            w2 = 1
    if w2 == 1:
        with warnings.catch_warnings(record=True) as rec2:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(
                C=float(C), penalty="l2", solver="lbfgs",
                fit_intercept=True, tol=1e-6, max_iter=5000,
            )
            clf.fit(Xtr, ytr)
            if any(issubclass(x.category, ConvergenceWarning) for x in rec2):
                w5 = 1
    return clf, int(np.max(clf.n_iter_)), w2, w5, time.process_time() - tc0, time.perf_counter() - tw0


def _deploy_episode_worker(args):
    e, names, y_tr, y_te, R_tr, R_va, R_full, ckpt_path = args
    if os.path.exists(ckpt_path):
        d = np.load(ckpt_path, allow_pickle=False)
        return e, True, float(d["ep_wall_s"]), int(d["w2_tot"]), int(d["w5_tot"])

    t_ep0 = time.perf_counter()
    K = len(names)
    N_te = len(y_te)
    correct = np.zeros((2, K, N_te), dtype=np.uint8)
    chosen_C = np.zeros(K, dtype=np.float64)
    reused_F = np.zeros(K, dtype=np.int8)
    r_va_scores = np.zeros((K, len(USER_C)), dtype=np.float64)
    # Per-model timing/warning summaries
    f_cpu = np.zeros(K, dtype=np.float64)
    t_tune_cpu = np.zeros(K, dtype=np.float64)
    t_full_cpu = np.zeros(K, dtype=np.float64)
    f_w2 = np.zeros(K, dtype=np.int8)
    f_w5 = np.zeros(K, dtype=np.int8)
    t_tune_w2 = np.zeros(K, dtype=np.int8)
    t_tune_w5 = np.zeros(K, dtype=np.int8)
    t_full_w2 = np.zeros(K, dtype=np.int8)
    t_full_w5 = np.zeros(K, dtype=np.int8)

    for k, mname in enumerate(names):
        Xtr_all = np.load(os.path.join(EMB_TR_DIR, f"{mname}_train.npy")).astype(np.float64)
        Xte = np.load(os.path.join(EMB_TE_DIR, f"{mname}_test.npy")).astype(np.float64)

        # User F: fixed C=1.0 on R_full
        clf_F, _, w2, w5, cs, _ = _fit_lr(Xtr_all[R_full], y_tr[R_full], 1.0)
        f_cpu[k], f_w2[k], f_w5[k] = cs, w2, w5
        pred_F = clf_F.predict(Xte)
        correct[0, k] = (pred_F == y_te).astype(np.uint8)

        # User T: tune USER_C on R_tr/R_va (ties -> smaller C)
        best_acc = -1.0
        best_c = USER_C[0]
        X_rtr, y_rtr = Xtr_all[R_tr], y_tr[R_tr]
        X_rva, y_rva = Xtr_all[R_va], y_tr[R_va]
        for ci, C in enumerate(USER_C):
            clf_c, _, cw2, cw5, ccs, _ = _fit_lr(X_rtr, y_rtr, C)
            t_tune_cpu[k] += ccs
            t_tune_w2[k] += cw2
            t_tune_w5[k] += cw5
            acc = float(np.mean(clf_c.predict(X_rva) == y_rva))
            r_va_scores[k, ci] = acc
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_c = C
        chosen_C[k] = best_c

        # Refit R_full with best_c (reuse F if best_c == 1.0)
        if abs(best_c - 1.0) < 1e-12:
            reused_F[k] = 1
            correct[1, k] = correct[0, k]
            t_full_cpu[k] = 0.0
        else:
            clf_T, _, tw2, tw5, tcs, _ = _fit_lr(Xtr_all[R_full], y_tr[R_full], best_c)
            t_full_cpu[k], t_full_w2[k], t_full_w5[k] = tcs, tw2, tw5
            pred_T = clf_T.predict(Xte)
            correct[1, k] = (pred_T == y_te).astype(np.uint8)

        del Xtr_all, Xte

    ep_wall = time.perf_counter() - t_ep0
    w2_tot = int(f_w2.sum() + t_tune_w2.sum() + t_full_w2.sum())
    w5_tot = int(f_w5.sum() + t_tune_w5.sum() + t_full_w5.sum())
    tmp_p = ckpt_path + ".tmp.npz"
    np.savez(
        tmp_p,
        correct=correct,
        chosen_C=chosen_C,
        reused_F=reused_F,
        r_va_scores=r_va_scores,
        f_cpu=f_cpu, t_tune_cpu=t_tune_cpu, t_full_cpu=t_full_cpu,
        f_w2=f_w2, f_w5=f_w5, t_tune_w2=t_tune_w2, t_tune_w5=t_tune_w5,
        t_full_w2=t_full_w2, t_full_w5=t_full_w5,
        ep_wall_s=np.float64(ep_wall),
        w2_tot=np.int32(w2_tot),
        w5_tot=np.int32(w5_tot),
    )
    os.replace(tmp_p, ckpt_path)
    return e, False, ep_wall, w2_tot, w5_tot


def independent_win(scores_1d):
    mx = float(np.max(scores_1d))
    mask = np.abs(scores_1d - mx) <= 1e-12
    return mask.astype(np.float64) / float(np.sum(mask))


def crossed_boot_ci(arr_e_n, labels, reps=BOOT_REPS, seed=BOOT_SEED):
    """Independent paired crossed bootstrap (episodes x within-class test items).
    arr_e_n: shape (E, N_test) in unit [0,1] (or diff in [-1,1]); returns pp point, 95% CI, 97.5% CI, ep-only 95% CI."""
    E, N = arr_e_n.shape
    pt = float(np.mean(arr_e_n) * 100.0)
    rng = np.random.default_rng(seed)
    uniq_cls = np.unique(labels)
    groups = [np.flatnonzero(labels == c) for c in uniq_cls]
    boot = np.empty(reps, dtype=np.float64)
    boot_ep = np.empty(reps, dtype=np.float64)
    ep_means = np.mean(arr_e_n, axis=1) * 100.0
    for j in range(0, reps, 100):
        er = rng.multinomial(E, np.full(E, 1.0 / E), 100)
        ix = np.concatenate([rng.choice(g, size=(100, len(g))) for g in groups], axis=1)
        counts = np.bincount((ix + N * np.arange(100)[:, None]).ravel(), minlength=100 * N).reshape(100, N)
        tmp = counts @ arr_e_n.T  # (100, E)
        boot[j:j+100] = 100.0 * np.sum(er * tmp, axis=1) / (E * N)
        boot_ep[j:j+100] = (er @ ep_means) / E
    lo95, hi95, lo975, hi975 = np.percentile(boot, [2.5, 97.5, 1.25, 98.75])
    ep_lo95, ep_hi95 = np.percentile(boot_ep, [2.5, 97.5])
    return pt, float(lo95), float(hi95), float(lo975), float(hi975), float(ep_lo95), float(ep_hi95)


def compute_banking77_c10_repeat():
    """Secondary repeat curve for Banking77 C=10 vs C=1 from read-only V11.5 cache."""
    v115_dir = os.path.join(ROOT, "outputs", "v11_5")
    dev_p = os.path.join(v115_dir, "B_dev", "dev_Banking77Classification.npz")
    dep_p = os.path.join(v115_dir, "C_deploy", "deploy_Banking77Classification.npz")
    if not (os.path.exists(dev_p) and os.path.exists(dep_p)):
        return pd.DataFrame()
    dev = np.load(dev_p, allow_pickle=False)
    dep = np.load(dep_p, allow_pickle=False)
    # V11.5 model order: check names
    mnames = list(dev["models"]) if "models" in dev else [
        "mpnet_base", "minilm_l6", "minilm_l12", "labse", "gtr_t5_base",
        "bert_base", "simcse_sup_bert", "simcse_unsup_bert", "contriever", "specter"
    ]
    # val_acc shape (24, 12, 3, 10), C=(0.1, 1.0, 10.0)
    val_acc = dev["val_acc"]
    # deploy test_correct: (24, 2, 10, N_test) or separate arrays? Check keys!
    if "corr_tune" in dep and "corr_fix" in dep:
        cf = dep["corr_fix"].astype(np.float64)   # (24, 10, N_te)
        ct = dep["corr_tune"].astype(np.float64)  # (24, 10, N_te)
    else:
        return pd.DataFrame()

    idx_map = {m: i for i, m in enumerate(mnames)}
    b77_pairs = [
        ("pair1_simcse_unsup_vs_labse", (idx_map["simcse_unsup_bert"], idx_map["labse"])),
        ("pair2_contriever_vs_gtr", (idx_map["contriever"], idx_map["gtr_t5_base"])),
    ]
    rows = []
    for pname, (iA, iB) in b77_pairs:
        for B in BUDGETS:
            # P = C=1 (idx 1), H = C=10 (idx 2)
            wP = np.zeros((24, 2))
            wH = np.zeros((24, 2))
            for e in range(24):
                sP = val_acc[e, :B, 1, [iA, iB]].mean(axis=0)
                sH = val_acc[e, :B, 2, [iA, iB]].mean(axis=0)
                wP[e] = independent_win(sP)
                wH[e] = independent_win(sH)
            # Evaluate under F and T
            uP_F = np.mean(wP[:, 0:1] * cf[:, iA, :] + wP[:, 1:2] * cf[:, iB, :]) * 100.0
            uH_F = np.mean(wH[:, 0:1] * cf[:, iA, :] + wH[:, 1:2] * cf[:, iB, :]) * 100.0
            uP_T = np.mean(wP[:, 0:1] * ct[:, iA, :] + wP[:, 1:2] * ct[:, iB, :]) * 100.0
            uH_T = np.mean(wH[:, 0:1] * ct[:, iA, :] + wH[:, 1:2] * ct[:, iB, :]) * 100.0
            dF = uH_F - uP_F
            dT = uH_T - uP_T
            J = (dT - dF) / 2.0
            rows.append({
                "dataset": "Banking77_V11_5", "scope": pname, "B": B,
                "U_P_F": round(uP_F, 4), "U_H_F": round(uH_F, 4), "dF_H_minus_P": round(dF, 4),
                "U_P_T": round(uP_T, 4), "U_H_T": round(uH_T, 4), "dT_H_minus_P": round(dT, 4),
                "J": round(J, 4), "wP_modelA": round(float(wP[:, 0].mean()), 4), "wH_modelA": round(float(wH[:, 0].mean()), 4),
            })
    return pd.DataFrame(rows)


def main():
    t0 = time.perf_counter()
    print("=== V11.6 MODULE C DEPLOY PROCESS 2 + INDEPENDENT RECOMPUTATION ===", flush=True)
    verify_dev_lock()

    with open(os.path.join(LOCK_DIR, "run_lock.json"), "r", encoding="utf-8") as f:
        rl = json.load(f)
    names = tuple(rl["locked_model_names"])
    K = len(names)
    E = 24

    # Extract test embeddings
    print(f"\n[TEST-EMB] Extracting CLINC150 test_official.parquet (4,500 rows) for {K} locked models...", flush=True)
    extract_test_embeddings(names)

    df_tr = pd.read_parquet(os.path.join(CLINC_DIR, "train_clean.parquet"))
    df_te = pd.read_parquet(os.path.join(CLINC_DIR, "test_official.parquet"))
    y_tr = df_tr["label"].to_numpy(np.int64)
    y_te = df_te["label"].to_numpy(np.int64)

    # Check train/test normalized text overlap (strictly AFTER dev lock!)
    tr_norm_set = set(df_tr["norm_text"].tolist())
    te_overlap_mask = df_te["norm_text"].isin(tr_norm_set).to_numpy()
    n_te_overlap = int(te_overlap_mask.sum())
    print(f"[OVERLAP] CLINC150 train_clean vs test_official normalized-text overlap: {n_te_overlap}/{len(df_te)} ({100*n_te_overlap/len(df_te):.2f}%)", flush=True)

    r_data = np.load(os.path.join(OUT_C, "c_dev_deploy_R_indices.npz"), allow_pickle=False)
    R_tr_all = r_data["R_tr"]
    R_va_all = r_data["R_va"]
    R_full_all = r_data["R_full"]

    # Parallel deployment across 24 episodes
    jobs = [
        (e, names, y_tr, y_te, R_tr_all[e], R_va_all[e], R_full_all[e], os.path.join(CKPT_DEP, f"ep{e:02d}.npz"))
        for e in range(E)
    ]
    print(f"\n[DEPLOY] Running 24 episodes x {K} models independent R deployment ({N_WORKERS} workers)...", flush=True)
    done_cnt = 0
    t_dep0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(_deploy_episode_worker, j) for j in jobs]
        for fut in as_completed(futs):
            e, cached, ep_w, w2, w5 = fut.result()
            done_cnt += 1
            el = time.perf_counter() - t_dep0
            eta = (el / done_cnt) * (E - done_cnt) / 60.0
            tag = "CACHED" if cached else f"{ep_w:.1f}s"
            print(f"  [DEP {done_cnt:2d}/24] ep={e:02d} ({tag}) w2k={w2} w5k={w5} | el={el/60:.1f}m ETA={eta:.1f}m", flush=True)

    # Assemble correct (24, 2, K, 4500) and deploy fit logs
    correct = np.zeros((E, 2, K, 4500), dtype=np.uint8)
    dep_rows = []
    for e in range(E):
        d = np.load(os.path.join(CKPT_DEP, f"ep{e:02d}.npz"), allow_pickle=False)
        correct[e] = d["correct"]
        for k, mname in enumerate(names):
            dep_rows.append({
                "episode": e, "model": mname,
                "chosen_C_T": float(d["chosen_C"][k]),
                "reused_F": int(d["reused_F"][k]),
                "f_cpu_s": round(float(d["f_cpu"][k]), 4),
                "t_tune_cpu_s": round(float(d["t_tune_cpu"][k]), 4),
                "t_full_cpu_s": round(float(d["t_full_cpu"][k]), 4),
                "f_w2": int(d["f_w2"][k]), "f_w5": int(d["f_w5"][k]),
                "t_tune_w2": int(d["t_tune_w2"][k]), "t_tune_w5": int(d["t_tune_w5"][k]),
                "t_full_w2": int(d["t_full_w2"][k]), "t_full_w5": int(d["t_full_w5"][k]),
                "acc_F_pct": round(float(d["correct"][0, k].mean() * 100.0), 4),
                "acc_T_pct": round(float(d["correct"][1, k].mean() * 100.0), 4),
            })
    df_dep_log = pd.DataFrame(dep_rows)
    df_dep_log.to_csv(os.path.join(OUT_C, "c_deploy_fit_logs.csv"), index=False)

    # Load dev-locked x, val_correct, val_n, w
    dev_d = np.load(os.path.join(OUT_C, "c_dev_locked_x_w.npz"), allow_pickle=False)
    x_dev = dev_d["x"]
    val_correct = dev_d["val_correct"]
    val_n = dev_d["val_n"]
    w_locked = dev_d["w"]

    # Build official input.npz
    inp_npz = os.path.join(OUT_C, "input.npz")
    np.savez(
        inp_npz,
        names=np.array(names, dtype="U32"),
        x=x_dev,
        w=w_locked,
        correct=correct,
        labels=y_te,
    )
    print(f"\n[OFFICIAL] Saved {inp_npz}. Running official design116.py...", flush=True)

    d116_out = os.path.join(OUT_C, "design116_out")
    if os.path.exists(d116_out):
        shutil.rmtree(d116_out)
    cmd = [sys.executable, "-B", os.path.join(ROOT, "outputs", "v11_6", "kit", "design116.py"), inp_npz, d116_out]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print("[OFFICIAL] design116.py succeeded!", flush=True)

    df_prim = pd.read_csv(os.path.join(d116_out, "primary.csv"))
    df_ctx = pd.read_csv(os.path.join(d116_out, "contexts.csv"))

    # === COMPLETELY INDEPENDENT RECOMPUTATION (NO design116 calls!) ===
    print("\n[INDEP-RECOMPUTE] Rebuilding w, 4-cells, J, dF, dT from raw val_correct/val_n and correct...", flush=True)
    x_ind = val_correct.astype(np.float64) / val_n.astype(np.float64)
    pools = (PAIRS[0], PAIRS[1], PAIRS[2], tuple(range(K)))
    w_ind = np.zeros((4, 4, 4, E, K), dtype=np.float64)
    for bi, B in enumerate(BUDGETS):
        for e in range(E):
            # mean across first B splits for each C (shape 3, K)
            m3 = np.mean(x_ind[e, :B, :, :], axis=0)
            mbest = np.max(m3, axis=0, keepdims=True)
            z = np.vstack([m3, mbest])  # (4, K)
            for si, pool in enumerate(pools):
                idx = list(pool)
                for ri in range(4):
                    w_ind[si, bi, ri, e, idx] = independent_win(z[ri, idx])

    max_w_err = float(np.max(np.abs(w_ind - w_locked)))
    assert max_w_err <= 1e-12, f"Independent w mismatch: {max_w_err}"

    # Verify contexts.csv point estimates <= 1e-8 pp
    max_ctx_err = 0.0
    u_em = np.mean(correct.astype(np.float64), axis=-1) * 100.0  # (E, 2, K)
    for row in df_ctx.itertuples():
        si = ("pair1", "pair2", "S1_pair", "panel").index(row.scope)
        bi = BUDGETS.index(int(row.B))
        ri = ("C0.1", "P_C1", "H_C10", "best3").index(row.selector)
        f_acc = float(np.mean(np.sum(w_ind[si, bi, ri] * u_em[:, 0, :], axis=1)))
        t_acc = float(np.mean(np.sum(w_ind[si, bi, ri] * u_em[:, 1, :], axis=1)))
        max_ctx_err = max(max_ctx_err, abs(f_acc - row.fixed_acc_pct), abs(t_acc - row.tuned_acc_pct))
    assert max_ctx_err <= 1e-8, f"Independent context error too large: {max_ctx_err}"

    # Verify primary.csv J, dF, dT <= 1e-8 pp
    # arr_e_n for pair1+pair2 average at B=12 (bi=3)
    corr_f = correct[:, 0, :, :].astype(np.float64)  # (E, K, N)
    corr_t = correct[:, 1, :, :].astype(np.float64)
    d_w_p12 = 0.5 * ((w_ind[0, 3, 2] - w_ind[0, 3, 1]) + (w_ind[1, 3, 2] - w_ind[1, 3, 1]))  # (E, K)
    df_en = np.einsum("ek,ekn->en", d_w_p12, corr_f)
    dt_en = np.einsum("ek,ekn->en", d_w_p12, corr_t)
    j_en = 0.5 * (dt_en - df_en)

    ind_prim_pts = [float(j_en.mean() * 100.0), float(df_en.mean() * 100.0), float(dt_en.mean() * 100.0)]
    max_prim_err = float(np.max(np.abs(np.array(ind_prim_pts) - df_prim["pp"].to_numpy())))
    assert max_prim_err <= 1e-8, f"Independent primary error too large: {max_prim_err}"
    print(f"[INDEP-RECOMPUTE] PASS! max_w_err={max_w_err:.2e}, max_ctx_err={max_ctx_err:.2e} pp, max_prim_err={max_prim_err:.2e} pp", flush=True)

    # Compute full per-scope table at B=12 (Primary avg + pair1, pair2, S1_pair, panel)
    scope_defs = [
        ("PRIMARY_pair1_pair2_avg", None),
        ("pair1_simcse_unsup_vs_labse", 0),
        ("pair2_contriever_vs_gtr", 1),
        ("S1_pair_simcse_sup_vs_mpnet", 2),
        ("panel_full_or_core", 3),
    ]
    scope_rows = []
    for sname, si in scope_defs:
        if si is None:
            wP = 0.5 * (w_ind[0, 3, 1] + w_ind[1, 3, 1])
            wH = 0.5 * (w_ind[0, 3, 2] + w_ind[1, 3, 2])
            wC01 = 0.5 * (w_ind[0, 3, 0] + w_ind[1, 3, 0])
            wB3 = 0.5 * (w_ind[0, 3, 3] + w_ind[1, 3, 3])
            disagree = float(0.5 * (
                np.mean(np.sum(np.abs(w_ind[0, 3, 2] - w_ind[0, 3, 1]), axis=1) > 1e-9) +
                np.mean(np.sum(np.abs(w_ind[1, 3, 2] - w_ind[1, 3, 1]), axis=1) > 1e-9)
            ))
        else:
            wP, wH, wC01, wB3 = w_ind[si, 3, 1], w_ind[si, 3, 2], w_ind[si, 3, 0], w_ind[si, 3, 3]
            disagree = float(np.mean(np.sum(np.abs(wH - wP), axis=1) > 1e-9))

        uPF = float(np.mean(np.einsum("ek,ekn->en", wP, corr_f)) * 100.0)
        uHF = float(np.mean(np.einsum("ek,ekn->en", wH, corr_f)) * 100.0)
        uPT = float(np.mean(np.einsum("ek,ekn->en", wP, corr_t)) * 100.0)
        uHT = float(np.mean(np.einsum("ek,ekn->en", wH, corr_t)) * 100.0)
        u01F = float(np.mean(np.einsum("ek,ekn->en", wC01, corr_f)) * 100.0)
        u01T = float(np.mean(np.einsum("ek,ekn->en", wC01, corr_t)) * 100.0)
        uB3F = float(np.mean(np.einsum("ek,ekn->en", wB3, corr_f)) * 100.0)
        uB3T = float(np.mean(np.einsum("ek,ekn->en", wB3, corr_t)) * 100.0)

        d_en_F = np.einsum("ek,ekn->en", wH - wP, corr_f)
        d_en_T = np.einsum("ek,ekn->en", wH - wP, corr_t)
        j_en_s = 0.5 * (d_en_T - d_en_F)
        j_pt, j_lo95, j_hi95, j_lo975, j_hi975, j_eplo, j_ephi = crossed_boot_ci(j_en_s, y_te)
        df_pt, df_lo95, df_hi95, df_lo975, df_hi975, _, _ = crossed_boot_ci(d_en_F, y_te)
        dt_pt, dt_lo95, dt_hi95, dt_lo975, dt_hi975, _, _ = crossed_boot_ci(d_en_T, y_te)

        # Match vs best single strategy: direct 4-cell AND formula check
        match_direct = 0.5 * (uPF + uHT) - max(0.5 * (uPF + uPT), 0.5 * (uHF + uHT))
        match_formula1 = min(-df_pt, dt_pt) / 2.0
        match_formula2 = (j_pt - abs(df_pt + dt_pt) / 2.0) / 2.0
        assert abs(match_direct - match_formula1) < 1e-9 and abs(match_direct - match_formula2) < 1e-9

        modal_P = names[int(np.argmax(wP.mean(0)))] if si is not None else "AVG_2PAIRS"
        modal_H = names[int(np.argmax(wH.mean(0)))] if si is not None else "AVG_2PAIRS"
        mass_P = float(wP.mean(0).max()) if si is not None else np.nan
        mass_H = float(wH.mean(0).max()) if si is not None else np.nan
        same_P = float((wP[::2] * wP[1::2]).sum(-1).mean()) if si is not None else np.nan
        same_H = float((wH[::2] * wH[1::2]).sum(-1).mean()) if si is not None else np.nan

        scope_rows.append({
            "scope": sname,
            "U_P_F": round(uPF, 4), "U_H_F": round(uHF, 4),
            "U_P_T": round(uPT, 4), "U_H_T": round(uHT, 4),
            "U_C01_F": round(u01F, 4), "U_C01_T": round(u01T, 4),
            "U_best3_F": round(uB3F, 4), "U_best3_T": round(uB3T, 4),
            "J_pp": round(j_pt, 4), "J_ci95": f"[{j_lo95:+.4f}, {j_hi95:+.4f}]",
            "J_ep_ci95": f"[{j_eplo:+.4f}, {j_ephi:+.4f}]",
            "dF_pp": round(df_pt, 4), "dF_ci975": f"[{df_lo975:+.4f}, {df_hi975:+.4f}]",
            "dT_pp": round(dt_pt, 4), "dT_ci975": f"[{dt_lo975:+.4f}, {dt_hi975:+.4f}]",
            "match_vs_best_single_pp": round(match_direct, 4),
            "disagree_rate_PH": round(disagree, 4),
            "modal_P": modal_P, "mass_P": round(mass_P, 4) if not np.isnan(mass_P) else np.nan,
            "modal_H": modal_H, "mass_H": round(mass_H, 4) if not np.isnan(mass_H) else np.nan,
            "same12_P": round(same_P, 4) if not np.isnan(same_P) else np.nan,
            "same12_H": round(same_H, 4) if not np.isnan(same_H) else np.nan,
        })
    df_scopes = pd.DataFrame(scope_rows)
    df_scopes.to_csv(os.path.join(OUT_C, "c1_external_primary_and_scopes.csv"), index=False)

    # Overlap-removed sensitivity for PRIMARY_pair1_pair2_avg
    keep_idx = np.flatnonzero(~te_overlap_mask)
    y_te_noov = y_te[keep_idx]
    j_no, j_no_l, j_no_h, _, _, _, _ = crossed_boot_ci(j_en[:, keep_idx], y_te_noov)
    df_no, _, _, df_no_l975, df_no_h975, _, _ = crossed_boot_ci(df_en[:, keep_idx], y_te_noov)
    dt_no, _, _, dt_no_l975, dt_no_h975, _, _ = crossed_boot_ci(dt_en[:, keep_idx], y_te_noov)
    ov_meta = {
        "n_test_official": int(len(y_te)),
        "n_test_overlap_with_train": n_te_overlap,
        "n_test_no_overlap": int(len(keep_idx)),
        "primary_no_overlap_J_pp": round(j_no, 4),
        "primary_no_overlap_J_ci95": [round(j_no_l, 4), round(j_no_h, 4)],
        "primary_no_overlap_dF_pp": round(df_no, 4),
        "primary_no_overlap_dF_ci975": [round(df_no_l975, 4), round(df_no_h975, 4)],
        "primary_no_overlap_dT_pp": round(dt_no, 4),
        "primary_no_overlap_dT_ci975": [round(dt_no_l975, 4), round(dt_no_h975, 4)],
    }
    with open(os.path.join(OUT_C, "c1_overlap_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(ov_meta, f, indent=2)

    # Direct user-level encoder comparisons on same R (F vs T)
    dir_rows = []
    for pname, (iA, iB) in [("pair1", (0, 1)), ("pair2", (2, 3)), ("S1_pair", (4, 5))]:
        diff_F_en = corr_f[:, iA, :] - corr_f[:, iB, :]
        diff_T_en = corr_t[:, iA, :] - corr_t[:, iB, :]
        f_pt, f_l, f_h, _, _, _, _ = crossed_boot_ci(diff_F_en, y_te)
        t_pt, t_l, t_h, _, _, _, _ = crossed_boot_ci(diff_T_en, y_te)
        f_ep = diff_F_en.mean(axis=1)
        t_ep = diff_T_en.mean(axis=1)
        simul_A_F_B_T = int(np.sum((f_ep > 1e-12) & (t_ep < -1e-12)))
        simul_B_F_A_T = int(np.sum((f_ep < -1e-12) & (t_ep > 1e-12)))
        dir_rows.append({
            "pair": pname, "model_A": names[iA], "model_B": names[iB],
            "F_A_minus_B_pp": round(f_pt, 4), "F_ci95": f"[{f_l:+.4f}, {f_h:+.4f}]",
            "T_A_minus_B_pp": round(t_pt, 4), "T_ci95": f"[{t_l:+.4f}, {t_h:+.4f}]",
            "F_favors_A_count": int(np.sum(f_ep > 1e-12)),
            "T_favors_B_count": int(np.sum(t_ep < -1e-12)),
            "simul_F_A_and_T_B": simul_A_F_B_T,
            "simul_F_B_and_T_A": simul_B_F_A_T,
        })
    df_direct = pd.DataFrame(dir_rows)
    df_direct.to_csv(os.path.join(OUT_C, "c2_direct_user_encoder_comparisons.csv"), index=False)

    # Repeat curves B=1,3,6,12 and B12-B1 paired crossed bootstrap
    rep_rows = []
    for sname, si in scope_defs:
        for bi, B in enumerate(BUDGETS):
            if si is None:
                wP = 0.5 * (w_ind[0, bi, 1] + w_ind[1, bi, 1])
                wH = 0.5 * (w_ind[0, bi, 2] + w_ind[1, bi, 2])
                w01 = 0.5 * (w_ind[0, bi, 0] + w_ind[1, bi, 0])
                # Oracle within pair1/pair2 averaged
                or_F = 0.5 * (np.max(u_em[:, 0, [0, 1]], axis=1) + np.max(u_em[:, 0, [2, 3]], axis=1)).mean()
                or_T = 0.5 * (np.max(u_em[:, 1, [0, 1]], axis=1) + np.max(u_em[:, 1, [2, 3]], axis=1)).mean()
            else:
                wP, wH, w01 = w_ind[si, bi, 1], w_ind[si, bi, 2], w_ind[si, bi, 0]
                pool = list(pools[si])
                or_F = float(np.max(u_em[:, 0, pool], axis=1).mean())
                or_T = float(np.max(u_em[:, 1, pool], axis=1).mean())
            uPF = float(np.mean(np.sum(wP * u_em[:, 0, :], axis=1)))
            uHF = float(np.mean(np.sum(wH * u_em[:, 0, :], axis=1)))
            uPT = float(np.mean(np.sum(wP * u_em[:, 1, :], axis=1)))
            uHT = float(np.mean(np.sum(wH * u_em[:, 1, :], axis=1)))
            u01F = float(np.mean(np.sum(w01 * u_em[:, 0, :], axis=1)))
            u01T = float(np.mean(np.sum(w01 * u_em[:, 1, :], axis=1)))
            rep_rows.append({
                "scope": sname, "B": B,
                "U_C01_F": round(u01F, 4), "U_P_F": round(uPF, 4), "U_H_F": round(uHF, 4),
                "dF_H_minus_P": round(uHF - uPF, 4),
                "U_C01_T": round(u01T, 4), "U_P_T": round(uPT, 4), "U_H_T": round(uHT, 4),
                "dT_H_minus_P": round(uHT - uPT, 4),
                "J_pp": round(0.5 * ((uHT - uPT) - (uHF - uPF)), 4),
                "regret_P_F": round(or_F - uPF, 4), "regret_H_F": round(or_F - uHF, 4),
                "regret_P_T": round(or_T - uPT, 4), "regret_H_T": round(or_T - uHT, 4),
            })

    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(os.path.join(OUT_C, "c3_repeat_curves_B1_3_6_12.csv"), index=False)

    # B12 - B1 paired crossed bootstrap for each scope
    b12m1_rows = []
    for sname, si in scope_defs:
        def get_w(bi, ri):
            if si is None:
                return 0.5 * (w_ind[0, bi, ri] + w_ind[1, bi, ri])
            return w_ind[si, bi, ri]
        for label_c, w12, w1, cmat in [
            ("P_self_F", get_w(3, 1), get_w(0, 1), corr_f),
            ("H_self_F", get_w(3, 2), get_w(0, 2), corr_f),
            ("H_minus_P_F", get_w(3, 2) - get_w(3, 1), get_w(0, 2) - get_w(0, 1), corr_f),
            ("P_self_T", get_w(3, 1), get_w(0, 1), corr_t),
            ("H_self_T", get_w(3, 2), get_w(0, 2), corr_t),
            ("H_minus_P_T", get_w(3, 2) - get_w(3, 1), get_w(0, 2) - get_w(0, 1), corr_t),
        ]:
            diff_en = np.einsum("ek,ekn->en", w12 - w1, cmat)
            pt, lo, hi, _, _, _, _ = crossed_boot_ci(diff_en, y_te)
            b12m1_rows.append({"scope": sname, "metric_B12_minus_B1": label_c, "pp": round(pt, 4), "ci95": f"[{lo:+.4f}, {hi:+.4f}]"})
        # J(12) - J(1)
        j12_en = 0.5 * (np.einsum("ek,ekn->en", get_w(3, 2) - get_w(3, 1), corr_t) - np.einsum("ek,ekn->en", get_w(3, 2) - get_w(3, 1), corr_f))
        j1_en = 0.5 * (np.einsum("ek,ekn->en", get_w(0, 2) - get_w(0, 1), corr_t) - np.einsum("ek,ekn->en", get_w(0, 2) - get_w(0, 1), corr_f))
        pt, lo, hi, _, _, _, _ = crossed_boot_ci(j12_en - j1_en, y_te)
        b12m1_rows.append({"scope": sname, "metric_B12_minus_B1": "J_B12_minus_B1", "pp": round(pt, 4), "ci95": f"[{lo:+.4f}, {hi:+.4f}]"})

        # S1 C=1 vs C=0.1 exhaustive subsets for S1_pair and panel
        if si in (2, 3):
            pool = list(pools[si])
            for B_sub in BUDGETS:
                subs = list(combinations(range(12), B_sub))
                w01_avg = np.zeros((E, K), dtype=np.float64)
                w10_avg = np.zeros((E, K), dtype=np.float64)
                for sub in subs:
                    sub_idx = list(sub)
                    m01 = x_ind[:, sub_idx, 0, :].mean(axis=1)  # (E, K)
                    m10 = x_ind[:, sub_idx, 1, :].mean(axis=1)  # (E, K)
                    for e in range(E):
                        w01_avg[e, pool] += independent_win(m01[e, pool])
                        w10_avg[e, pool] += independent_win(m10[e, pool])
                w01_avg /= len(subs)
                w10_avg /= len(subs)
                g_F = float(np.mean(np.sum((w10_avg - w01_avg) * u_em[:, 0, :], axis=1)))
                g_T = float(np.mean(np.sum((w10_avg - w01_avg) * u_em[:, 1, :], axis=1)))
                b12m1_rows.append({
                    "scope": sname,
                    "metric_B12_minus_B1": f"S1_C1_minus_C01_exhaustive_B{B_sub} (n={len(subs)})",
                    "pp": round(g_T, 4),
                    "ci95": f"F={g_F:+.4f} pp | T={g_T:+.4f} pp",
                })
    df_b12m1 = pd.DataFrame(b12m1_rows)
    df_b12m1.to_csv(os.path.join(OUT_C, "c3_repeat_B12_minus_B1_and_S1_subsets.csv"), index=False)

    # Banking77 C=10 vs C=1 repeat curve (from V11.5 read-only)
    df_b77 = compute_banking77_c10_repeat()
    if len(df_b77) > 0:
        df_b77.to_csv(os.path.join(OUT_C, "c4_banking77_c10_repeat.csv"), index=False)

    print("\n=== MODULE C: OFFICIAL design116.py PRIMARY RESULT (CLINC150, B=12) ===")
    print(df_prim.to_string(index=False))
    print("\n=== MODULE C: PER-SCOPE SUMMARY (B=12) ===")
    print(df_scopes[["scope", "U_P_F", "U_H_F", "U_P_T", "U_H_T", "J_pp", "J_ci95", "dF_pp", "dT_pp", "match_vs_best_single_pp", "disagree_rate_PH"]].to_string(index=False))
    print(f"\nDONE V11.6 MODULE C DEPLOY PROCESS 2 in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
