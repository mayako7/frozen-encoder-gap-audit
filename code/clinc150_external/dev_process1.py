from pathlib import Path
"""
V11.6 Module C - Step 2c: Strict Dev-Only Process 1 (CLINC150)
- Installs sys.addaudithook blocking ANY access to CLINC150 test files/embeddings.
- Runs 24 episodes x 12 D-splits x 3 C (0.1, 1.0, 10.0) x K models (from run_lock.json).
- 6 parallel workers (OMP=OPENBLAS=MKL=1), atomic per-episode checkpoints.
- Computes x (24,12,3,K) and w = design116.choices(x, names) (4,4,4,24,K).
- Locks outputs/v11_6/C_external/c_dev_locked.sha256 BEFORE Process 2 can start.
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
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed

# Install strict IO audit hook BEFORE reading any data
_IO_LOG = []
_CLINC_TOKEN = "clinc150"


def _audit_hook(event, args):
    if event == "open" and args:
        p = str(args[0]).replace("\\", "/").lower()
        if _CLINC_TOKEN in p:
            if "test_official" in p or "embs_test" in p or "/test" in p:
                raise PermissionError(f"[AUDIT-BLOCK] Dev Process 1 attempted to open test file: {args[0]}")
            _IO_LOG.append(f"{datetime.now(timezone.utc).isoformat()}  {event}  {args[0]}")


sys.addaudithook(_audit_hook)

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.join(ROOT, "outputs", "v11_6", "kit"))
import design116

CLINC_DIR = os.path.join(ROOT, "data", "raw", "v11_6", "clinc150")
EMB_TR_DIR = os.path.join(CLINC_DIR, "embs_train")
LOCK_DIR = os.path.join(ROOT, "outputs", "v11_6", "00_lock")
OUT_C = os.path.join(ROOT, "outputs", "v11_6", "C_external")
CKPT_DIR = os.path.join(OUT_C, "checkpoints_dev")
os.makedirs(CKPT_DIR, exist_ok=True)

N_WORKERS = 6


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_episode_worker(args):
    """Run all 12 splits x 3 C x K models for one episode e, saving atomic checkpoint."""
    e, names, y, ckpt_path = args
    # Re-install hook inside spawned worker
    def _worker_hook(event, a):
        if event == "open" and a:
            p = str(a[0]).replace("\\", "/").lower()
            if "clinc150" in p and ("test_official" in p or "embs_test" in p or "/test" in p):
                raise PermissionError(f"[WORKER-AUDIT-BLOCK] {a[0]}")
    sys.addaudithook(_worker_hook)

    if os.path.exists(ckpt_path):
        d = np.load(ckpt_path)
        return e, True, float(d["ep_wall_s"]), int(d["warn_2000"].sum()), int(d["warn_5000"].sum())

    t_ep0 = time.perf_counter()
    D_splits, (R_tr, R_va) = design116.sample(y, e)
    R_full = np.concatenate([R_tr, R_va])
    K = len(names)
    S = len(D_splits)
    NC = len(design116.DEV_C)

    val_correct = np.zeros((S, NC, K), dtype=np.int32)
    val_n = np.zeros((S, NC, K), dtype=np.int32)
    val_acc = np.zeros((S, NC, K), dtype=np.float64)
    n_iter_arr = np.zeros((S, NC, K), dtype=np.int32)
    warn_2000 = np.zeros((S, NC, K), dtype=np.int8)
    warn_5000 = np.zeros((S, NC, K), dtype=np.int8)
    cpu_arr = np.zeros((S, NC, K), dtype=np.float64)
    wall_arr = np.zeros((S, NC, K), dtype=np.float64)

    # Load each model one at a time to keep worker RAM tiny
    for k, mname in enumerate(names):
        X = np.load(os.path.join(EMB_TR_DIR, f"{mname}_train.npy")).astype(np.float64)
        for s_idx, (tr_idx, va_idx) in enumerate(D_splits):
            Xtr, ytr = X[tr_idx], y[tr_idx]
            Xva, yva = X[va_idx], y[va_idx]
            nv = len(yva)
            for c_idx, C in enumerate(design116.DEV_C):
                tw0 = time.perf_counter()
                tc0 = time.process_time()
                w2 = 0
                w5 = 0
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
                pred = clf.predict(Xva)
                nc = int(np.sum(pred == yva))
                tc = time.process_time() - tc0
                tw = time.perf_counter() - tw0

                val_correct[s_idx, c_idx, k] = nc
                val_n[s_idx, c_idx, k] = nv
                val_acc[s_idx, c_idx, k] = nc / nv
                n_iter_arr[s_idx, c_idx, k] = int(np.max(clf.n_iter_))
                warn_2000[s_idx, c_idx, k] = w2
                warn_5000[s_idx, c_idx, k] = w5
                cpu_arr[s_idx, c_idx, k] = tc
                wall_arr[s_idx, c_idx, k] = tw
        del X

    ep_wall = time.perf_counter() - t_ep0
    tmp_path = ckpt_path + ".tmp.npz"
    np.savez(
        tmp_path,
        val_correct=val_correct,
        val_n=val_n,
        val_acc=val_acc,
        n_iter=n_iter_arr,
        warn_2000=warn_2000,
        warn_5000=warn_5000,
        cpu_s=cpu_arr,
        wall_s=wall_arr,
        R_tr=R_tr.astype(np.int64),
        R_va=R_va.astype(np.int64),
        R_full=R_full.astype(np.int64),
        ep_wall_s=np.float64(ep_wall),
    )
    os.replace(tmp_path, ckpt_path)
    return e, False, ep_wall, int(warn_2000.sum()), int(warn_5000.sum())


def main():
    t0 = time.perf_counter()
    with open(os.path.join(LOCK_DIR, "run_lock.json"), "r", encoding="utf-8") as f:
        rl = json.load(f)
    panel = rl["locked_panel"]
    names = tuple(rl["locked_model_names"])
    assert panel in ("FULL", "CORE"), f"Invalid locked panel: {panel}"
    K = len(names)
    print(f"=== V11.6 MODULE C DEV PROCESS 1 | panel={panel} (K={K}) | 24 episodes | {N_WORKERS} workers ===", flush=True)

    df_tr = pd.read_parquet(os.path.join(CLINC_DIR, "train_clean.parquet"))
    y = df_tr["label"].to_numpy(np.int64)

    jobs = [(e, names, y, os.path.join(CKPT_DIR, f"ep{e:02d}.npz")) for e in range(design116.E)]
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(_run_episode_worker, j) for j in jobs]
        for fut in as_completed(futs):
            e, cached, ep_w, w2, w5 = fut.result()
            done_cnt += 1
            elapsed = time.perf_counter() - t0
            rate = elapsed / done_cnt
            eta_min = rate * (design116.E - done_cnt) / 60.0
            tag = "CACHED" if cached else f"{ep_w:.1f}s"
            print(f"  [DEV {done_cnt:2d}/24] ep={e:02d} ({tag}) w2k={w2} w5k={w5} | elapsed={elapsed/60:.1f}m ETA={eta_min:.1f}m", flush=True)

    # Assemble all 24 episodes strictly in order 0..23
    E = design116.E
    S = 12
    NC = len(design116.DEV_C)
    x = np.zeros((E, S, NC, K), dtype=np.float64)
    val_correct = np.zeros((E, S, NC, K), dtype=np.int32)
    val_n = np.zeros((E, S, NC, K), dtype=np.int32)
    R_tr_all = np.zeros((E, 150 * 8), dtype=np.int64)
    R_va_all = np.zeros((E, 150 * 8), dtype=np.int64)
    R_full_all = np.zeros((E, 150 * 16), dtype=np.int64)
    fit_rows = []

    for e in range(E):
        d = np.load(os.path.join(CKPT_DIR, f"ep{e:02d}.npz"))
        x[e] = d["val_acc"]
        val_correct[e] = d["val_correct"]
        val_n[e] = d["val_n"]
        R_tr_all[e] = d["R_tr"]
        R_va_all[e] = d["R_va"]
        R_full_all[e] = d["R_full"]
        ni = d["n_iter"]
        w2 = d["warn_2000"]
        w5 = d["warn_5000"]
        cs = d["cpu_s"]
        ws = d["wall_s"]
        for s_idx in range(S):
            for c_idx, C in enumerate(design116.DEV_C):
                for k, mname in enumerate(names):
                    fit_rows.append({
                        "episode": e, "split": s_idx, "C": C, "model": mname,
                        "val_correct": int(val_correct[e, s_idx, c_idx, k]),
                        "val_n": int(val_n[e, s_idx, c_idx, k]),
                        "n_iter": int(ni[s_idx, c_idx, k]),
                        "warn_2000": int(w2[s_idx, c_idx, k]),
                        "warn_5000": int(w5[s_idx, c_idx, k]),
                        "cpu_s": round(float(cs[s_idx, c_idx, k]), 4),
                        "wall_s": round(float(ws[s_idx, c_idx, k]), 4),
                    })

    assert np.isfinite(x).all() and (x >= 0.0).all() and (x <= 1.0).all()
    w = design116.choices(x, names)
    assert w.shape == (4, 4, 4, E, K) and np.allclose(w.sum(axis=-1), 1.0, atol=1e-12)

    dev_npz = os.path.join(OUT_C, "c_dev_locked_x_w.npz")
    np.savez(
        dev_npz,
        names=np.array(names, dtype="U32"),
        x=x,
        val_correct=val_correct,
        val_n=val_n,
        w=w,
    )
    r_npz = os.path.join(OUT_C, "c_dev_deploy_R_indices.npz")
    np.savez(r_npz, R_tr=R_tr_all, R_va=R_va_all, R_full=R_full_all)

    df_log = pd.DataFrame(fit_rows)
    log_csv = os.path.join(OUT_C, "c_dev_fit_logs.csv")
    df_log.to_csv(log_csv, index=False)

    io_log_path = os.path.join(OUT_C, "c_dev_io_audit.log")
    with open(io_log_path, "w", encoding="utf-8") as f:
        f.write(f"# V11.6 Dev Process 1 IO Audit Log (test access strictly blocked)\n")
        f.write(f"# Finished UTC: {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"# Total CLINC150 open events: {len(_IO_LOG)}\n")
        for line in _IO_LOG:
            f.write(line + "\n")

    lock_utc = datetime.now(timezone.utc).isoformat()
    lock_lines = [
        f"# V11.6 DEV PROCESS 1 LOCKED UTC: {lock_utc}",
        f"{sha256_file(dev_npz)}  outputs/v11_6/C_external/c_dev_locked_x_w.npz",
        f"{sha256_file(r_npz)}  outputs/v11_6/C_external/c_dev_deploy_R_indices.npz",
        f"{sha256_file(log_csv)}  outputs/v11_6/C_external/c_dev_fit_logs.csv",
        f"{sha256_file(io_log_path)}  outputs/v11_6/C_external/c_dev_io_audit.log",
        f"{sha256_file(os.path.join(LOCK_DIR, 'run_lock.json'))}  outputs/v11_6/00_lock/run_lock.json",
        f"{sha256_file(os.path.abspath(__file__))}  scripts/v11_6/step2c_C_dev_process1.py",
    ]
    sha_path = os.path.join(OUT_C, "c_dev_locked.sha256")
    with open(sha_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lock_lines) + "\n")

    tot_w2 = int(df_log["warn_2000"].sum())
    tot_w5 = int(df_log["warn_5000"].sum())
    tot_cpu = float(df_log["cpu_s"].sum())
    tot_wall = time.perf_counter() - t0
    print(f"\n[DEV-LOCK] DONE in {tot_wall/60:.2f} min! Total fits={len(df_log)}, cpu={tot_cpu:.1f}s, warn2k={tot_w2}, warn5k={tot_w5}", flush=True)
    print(f"[DEV-LOCK] Locked SHA256 -> {sha_path}", flush=True)


if __name__ == "__main__":
    main()
