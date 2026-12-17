from pathlib import Path
"""
V11.6 Module C - Step 2b: Extract CLINC150 Train Embeddings ONLY + Blind Timing Preflight + run_lock.json
- Strictly follows scripts/v10_4/step3_mteb_10models_all_tasks.py extraction & pooling.
- Sanity-checks all 10 encoders against cached MassiveIntent train embeddings (first 8 texts).
- Extracts CLINC150 train_clean embeddings ONLY (NEVER touches test_official.parquet!).
- Runs a blind timing preflight (6 workers, OMP=OPENBLAS=MKL=1) on episode 0 (no accuracies,
  no winners, no validation predictions printed or saved!).
- Locks panel (FULL vs CORE) based on wall-clock budget (<=150 min with 25% safety margin)
  and writes outputs/v11_6/00_lock/run_lock.json + run_lock_receipt.txt.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import json
import time
import hashlib
import platform
import warnings
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.path.join(ROOT, "outputs", "v11_6", "kit"))
import design116

MS_OLD = os.path.join(ROOT, "data", "raw", "v10_2", "ms_models")
MS_NEW = os.path.join(ROOT, "data", "raw", "v10_4", "ms_models")
EMB_V103 = os.path.join(ROOT, "data", "raw", "v10_3", "mteb_embs")
EMB_V104 = os.path.join(ROOT, "data", "raw", "v10_4", "mteb_embs")
DS_V103 = os.path.join(ROOT, "data", "raw", "v10_3", "mteb_datasets")

CLINC_DIR = os.path.join(ROOT, "data", "raw", "v11_6", "clinc150")
EMB_TR_DIR = os.path.join(CLINC_DIR, "embs_train")
LOCK_DIR = os.path.join(ROOT, "outputs", "v11_6", "00_lock")
os.makedirs(EMB_TR_DIR, exist_ok=True)
os.makedirs(LOCK_DIR, exist_ok=True)

# Exact mapping for design116.FULL (strictly ordered!)
MODEL_SPECS = {
    "simcse_unsup_bert": (MS_NEW, "pooler_raw", False),
    "labse":             (MS_NEW, "cls_dense_tanh_l2", True),
    "contriever":        (MS_NEW, "mean_raw", False),
    "gtr_t5_base":       (MS_NEW, "t5_mean_dense_l2", True),
    "simcse_sup_bert":   (MS_NEW, "pooler_raw", False),
    "mpnet_base":        (MS_OLD, "mean_l2", True),
    "minilm_l6":         (MS_OLD, "mean_l2", True),
    "minilm_l12":        (MS_NEW, "mean_l2", True),
    "bert_base":         (MS_OLD, "mean_raw", False),
    "specter":           (MS_NEW, "cls_raw", False),
}
assert tuple(MODEL_SPECS.keys()) == design116.FULL

N_WORKERS = 6
BUDGET_C_MAX_MIN = 150.0  # out of 240 min total, leaving >=90 min for A+B+test+QC


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _blind_fit_worker(args):
    """Fits Dev (12 splits x 3 C) + Deploy R worst-case (1 F + 5 T_tr + 1 T_full) for ONE model on ep 0.
    Strictly returns ONLY timing & iteration stats (NO accuracy, NO predictions!)."""
    mname, emb_path, y, D_splits, R_tr, R_va, R_full = args
    X = np.load(emb_path).astype(np.float64)

    t_dev_wall0 = time.perf_counter()
    t_dev_cpu0 = time.process_time()
    dev_warns = 0
    dev_fits = 0
    for tr_idx, va_idx in D_splits:
        Xtr, ytr = X[tr_idx], y[tr_idx]
        for C in design116.DEV_C:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                clf = LogisticRegression(
                    C=float(C), penalty="l2", solver="lbfgs",
                    fit_intercept=True, tol=1e-6, max_iter=2000,
                )
                clf.fit(Xtr, ytr)
                if any(issubclass(x.category, ConvergenceWarning) for x in w):
                    dev_warns += 1
                    clf = LogisticRegression(
                        C=float(C), penalty="l2", solver="lbfgs",
                        fit_intercept=True, tol=1e-6, max_iter=5000,
                    )
                    clf.fit(Xtr, ytr)
            dev_fits += 1
    dev_wall = time.perf_counter() - t_dev_wall0
    dev_cpu = time.process_time() - t_dev_cpu0

    # Worst-case Deploy R timing: F(C=1 on R_full) + T(5 C on R_tr + 1 refit C=10 on R_full)
    t_dep_wall0 = time.perf_counter()
    t_dep_cpu0 = time.process_time()
    dep_warns = 0
    dep_fits = 0
    X_rtr, y_rtr = X[R_tr], y[R_tr]
    X_rf, y_rf = X[R_full], y[R_full]
    for C in design116.USER_C:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(
                C=float(C), penalty="l2", solver="lbfgs",
                fit_intercept=True, tol=1e-6, max_iter=2000,
            )
            clf.fit(X_rtr, y_rtr)
            if any(issubclass(x.category, ConvergenceWarning) for x in w):
                dep_warns += 1
        dep_fits += 1
    for C in (1.0, 10.0):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(
                C=float(C), penalty="l2", solver="lbfgs",
                fit_intercept=True, tol=1e-6, max_iter=2000,
            )
            clf.fit(X_rf, y_rf)
            if any(issubclass(x.category, ConvergenceWarning) for x in w):
                dep_warns += 1
        dep_fits += 1
    dep_wall = time.perf_counter() - t_dep_wall0
    dep_cpu = time.process_time() - t_dep_cpu0

    return {
        "model": mname,
        "dev_fits": dev_fits,
        "dev_warns": dev_warns,
        "dev_wall_s": round(dev_wall, 3),
        "dev_cpu_s": round(dev_cpu, 3),
        "dep_fits": dep_fits,
        "dep_warns": dep_warns,
        "dep_wall_s": round(dep_wall, 3),
        "dep_cpu_s": round(dep_cpu, 3),
    }


def extract_all_train():
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel, T5EncoderModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXTRACT] Device={device} (torch={torch.__version__})", flush=True)

    df_tr = pd.read_parquet(os.path.join(CLINC_DIR, "train_clean.parquet"))
    texts_tr = df_tr["text"].astype(str).tolist()

    # Load 8 MassiveIntent texts for sanity verification
    df_mi = pd.read_parquet(os.path.join(DS_V103, "MassiveIntentClassification", "train.parquet"))
    mi_texts_8 = df_mi["text"].astype(str).iloc[:8].tolist()

    model_meta = {}
    for mname in design116.FULL:
        ms_base, pooling, native_l2 = MODEL_SPECS[mname]
        mdir = os.path.join(ms_base, mname)
        assert os.path.isdir(mdir), f"Missing local model dir: {mdir}"

        # Load config metadata
        cfg_path = os.path.join(mdir, "config.json")
        cfg_meta = {}
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg_meta = {
                "architectures": cfg.get("architectures"),
                "model_type": cfg.get("model_type"),
                "_name_or_path": cfg.get("_name_or_path"),
                "hidden_size": cfg.get("hidden_size", cfg.get("d_model")),
            }

        out_path = os.path.join(EMB_TR_DIR, f"{mname}_train.npy")
        tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
        if pooling.startswith("t5_"):
            mod = T5EncoderModel.from_pretrained(mdir, local_files_only=True).to(device).eval()
        else:
            mod = AutoModel.from_pretrained(mdir, local_files_only=True).to(device).eval()

        dense_w, dense_b = None, None
        dense_bin = os.path.join(mdir, "2_Dense", "pytorch_model.bin")
        has_dense = False
        if os.path.exists(dense_bin) and ("dense" in pooling):
            sd = torch.load(dense_bin, map_location=device, weights_only=True)
            dense_w = sd["linear.weight"].float().to(device)
            dense_b = sd["linear.bias"].float().to(device) if "linear.bias" in sd else None
            has_dense = True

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

        # Sanity check against cached MassiveIntent train[:8]
        mi_ref_p = os.path.join(EMB_V104, "MassiveIntentClassification", f"{mname}_train.npy")
        if not os.path.exists(mi_ref_p):
            mi_ref_p = os.path.join(EMB_V103, "MassiveIntentClassification", f"{mname}_train.npy")
        mi_ref = np.load(mi_ref_p)[:8]
        mi_new = encode(mi_texts_8, bs=8)
        max_abs = float(np.max(np.abs(mi_new - mi_ref)))
        cos_min = float(np.min(np.sum(mi_new * mi_ref, axis=1) / (np.linalg.norm(mi_new, axis=1) * np.linalg.norm(mi_ref, axis=1))))
        assert cos_min > 0.9999 and max_abs < 2e-2, f"Sanity check FAILED for {mname}: cos_min={cos_min}, max_abs={max_abs}"

        t0 = time.perf_counter()
        if not os.path.exists(out_path):
            Xtr = encode(texts_tr, bs=32)
            assert Xtr.shape[0] == len(texts_tr) and np.isfinite(Xtr).all()
            np.save(out_path, Xtr)
            ext_s = time.perf_counter() - t0
        else:
            Xtr = np.load(out_path)
            ext_s = 0.0

        norms = np.linalg.norm(Xtr.astype(np.float64), axis=1)
        rms = float(np.sqrt(np.mean(norms ** 2)))
        model_meta[mname] = {
            "local_dir": mdir,
            "config": cfg_meta,
            "tokenizer_class": type(tok).__name__,
            "pooling": pooling,
            "has_2_dense": has_dense,
            "native_l2": native_l2,
            "max_length": 256,
            "dropout_disabled_eval": True,
            "dtype": str(Xtr.dtype),
            "shape_train": list(Xtr.shape),
            "mean_l2_norm_train": round(float(np.mean(norms)), 6),
            "rms_norm_train": round(rms, 6),
            "massiveintent_8_sanity_max_abs": round(max_abs, 6),
            "massiveintent_8_sanity_min_cos": round(cos_min, 8),
            "extract_wall_s": round(ext_s, 2),
            "train_npy_sha256": sha256_file(out_path),
        }
        print(f"  [{mname:18s}] shape={Xtr.shape} rms={rms:.4f} sanity_cos={cos_min:.7f} max_abs={max_abs:.5f} ({ext_s:.1f}s)", flush=True)

        del mod
        if device == "cuda":
            torch.cuda.empty_cache()

    return model_meta


def verify_all_24_episodes(y):
    """Verify design116.sample(y, e) isolation & reuse statistics across all 24 episodes."""
    D_union = set()
    R_union = set()
    ep_hashes = []
    for e in range(design116.E):
        D_splits, (R_tr, R_va) = design116.sample(y, e)
        R_full = np.concatenate([R_tr, R_va])
        d_ep = set(np.concatenate([np.concatenate([tr, va]) for tr, va in D_splits]).tolist())
        r_ep = set(R_full.tolist())
        assert d_ep.isdisjoint(r_ep), f"Episode {e} D and R overlap!"
        assert len(R_tr) == 150 * 8 and len(R_va) == 150 * 8 and len(R_full) == 150 * 16
        assert set(R_tr.tolist()).isdisjoint(set(R_va.tolist()))
        D_union |= d_ep
        R_union |= r_ep
        h = hashlib.sha256()
        for tr, va in D_splits:
            h.update(tr.astype(np.int64).tobytes())
            h.update(va.astype(np.int64).tobytes())
        h.update(R_tr.astype(np.int64).tobytes())
        h.update(R_va.astype(np.int64).tobytes())
        ep_hashes.append(h.hexdigest())
    assert D_union.isdisjoint(R_union), "Cross-episode D_union and R_union overlap!"
    all_idx_hash = hashlib.sha256("".join(ep_hashes).encode("utf-8")).hexdigest()
    return {
        "n_episodes": design116.E,
        "seed": design116.SEED,
        "D_union_size": len(D_union),
        "R_union_size": len(R_union),
        "D_R_cross_episode_overlap": 0,
        "D_reuse_ratio": round(24 * 150 * 16 / len(D_union), 3),
        "R_reuse_ratio": round(24 * 150 * 16 / len(R_union), 3),
        "all_episodes_index_sha256": all_idx_hash,
    }


def main():
    t0_all = time.perf_counter()
    print("=== V11.6 MODULE C STEP 2b: EXTRACT TRAIN EMBS + BLIND PREFLIGHT ===", flush=True)
    model_meta = extract_all_train()

    df_tr = pd.read_parquet(os.path.join(CLINC_DIR, "train_clean.parquet"))
    y = df_tr["label"].to_numpy(np.int64)
    sample_audit = verify_all_24_episodes(y)
    print(f"[SAMPLE-AUDIT] D_union={sample_audit['D_union_size']} R_union={sample_audit['R_union_size']} overlap=0 hash={sample_audit['all_episodes_index_sha256'][:16]}", flush=True)

    # Blind timing preflight on episode 0 (6 workers, matching production concurrency!)
    D_splits, (R_tr, R_va) = design116.sample(y, 0)
    R_full = np.concatenate([R_tr, R_va])
    print(f"\n[PREFLIGHT] Running blind timing preflight on ep=0 with {N_WORKERS} workers (NO accuracy/winners computed)...", flush=True)

    # Run CORE (6 models) in parallel across 6 workers
    t_core0 = time.perf_counter()
    core_args = [(m, os.path.join(EMB_TR_DIR, f"{m}_train.npy"), y, D_splits, R_tr, R_va, R_full) for m in design116.CORE]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        core_res = list(ex.map(_blind_fit_worker, core_args))
    core_wall_ep0 = time.perf_counter() - t_core0

    # Run EXTRA 4 models in parallel
    extra_models = [m for m in design116.FULL if m not in design116.CORE]
    t_ext0 = time.perf_counter()
    ext_args = [(m, os.path.join(EMB_TR_DIR, f"{m}_train.npy"), y, D_splits, R_tr, R_va, R_full) for m in extra_models]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        ext_res = list(ex.map(_blind_fit_worker, ext_args))
    ext_wall_ep0 = time.perf_counter() - t_ext0

    all_res = core_res + ext_res
    core_cpu_ep0 = sum(r["dev_cpu_s"] + r["dep_cpu_s"] for r in core_res)
    full_cpu_ep0 = sum(r["dev_cpu_s"] + r["dep_cpu_s"] for r in all_res)
    # In production, 24 episodes run in parallel across 6 workers (4 episodes per worker):
    # Wall-clock ~ (24 / 6) * (single-episode single-core CPU time) * contention_factor(1.15) * margin(1.25)
    # Better yet: directly use measured parallel wall-clock for ep0!
    # Wait: for CORE (6 models on 6 workers), 1 ep took core_wall_ep0. So 24 eps ~ 24 * core_wall_ep0!
    # For FULL (10 models on 6 workers), 1 ep across 6 workers ~ (full_cpu_ep0 / N_WORKERS) * (core_wall_ep0 / (core_cpu_ep0 / N_WORKERS))
    contention = core_wall_ep0 / max(core_cpu_ep0 / N_WORKERS, 1e-6)
    est_core_wall_min = (core_cpu_ep0 / N_WORKERS) * contention * 24.0 * 1.25 / 60.0
    est_full_wall_min = (full_cpu_ep0 / N_WORKERS) * contention * 24.0 * 1.25 / 60.0

    for r in all_res:
        print(f"  {r['model']:18s} | dev={r['dev_cpu_s']:5.1f}s (w={r['dev_warns']}) | dep={r['dep_cpu_s']:4.1f}s (w={r['dep_warns']})", flush=True)
    print(f"[PREFLIGHT] ep0 core_wall={core_wall_ep0:.1f}s core_cpu={core_cpu_ep0:.1f}s contention={contention:.2f}x", flush=True)
    print(f"[PREFLIGHT] Est 24 eps (with 25% margin): CORE={est_core_wall_min:.1f} min | FULL={est_full_wall_min:.1f} min (budget={BUDGET_C_MAX_MIN:.0f} min)", flush=True)

    if est_full_wall_min <= BUDGET_C_MAX_MIN:
        locked_panel = "FULL"
        locked_names = list(design116.FULL)
        est_selected_min = est_full_wall_min
    elif est_core_wall_min <= BUDGET_C_MAX_MIN:
        locked_panel = "CORE"
        locked_names = list(design116.CORE)
        est_selected_min = est_core_wall_min
    else:
        locked_panel = "INFEASIBLE"
        locked_names = []
        est_selected_min = est_core_wall_min

    print(f"[PREFLIGHT] LOCKED PANEL = {locked_panel} ({len(locked_names)} models, est={est_selected_min:.1f} min)", flush=True)

    # Read data hashes
    prep_meta_path = os.path.join(CLINC_DIR, "clinc150_prep_meta.json")
    with open(prep_meta_path, "r", encoding="utf-8") as f:
        prep_meta = json.load(f)

    import torch
    run_lock = {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "locked_panel": locked_panel,
        "locked_model_names": locked_names,
        "test_accessed": False,
        "test_embeddings_extracted": False,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "cpu_count": os.cpu_count(),
            "n_workers": N_WORKERS,
            "blas_threads_per_worker": 1,
        },
        "clinc150_data": {
            "commit_sha": prep_meta["commit_sha"],
            "artifacts_sha256": prep_meta["artifacts_sha256"],
            "train_dedup": {k: v for k, v in prep_meta["train_dedup"].items() if k != "conflict_examples"},
        },
        "sample_audit": sample_audit,
        "blind_preflight": {
            "episode": 0,
            "n_workers": N_WORKERS,
            "core_wall_ep0_s": round(core_wall_ep0, 2),
            "ext_wall_ep0_s": round(ext_wall_ep0, 2),
            "core_cpu_ep0_s": round(core_cpu_ep0, 2),
            "full_cpu_ep0_s": round(full_cpu_ep0, 2),
            "contention_factor": round(contention, 3),
            "est_core_24ep_min_with_25pct_margin": round(est_core_wall_min, 2),
            "est_full_24ep_min_with_25pct_margin": round(est_full_wall_min, 2),
            "budget_cap_min": BUDGET_C_MAX_MIN,
            "per_model_timing": all_res,
        },
        "models": model_meta,
        "scripts_sha256": {
            "design116.py": sha256_file(os.path.join(ROOT, "outputs", "v11_6", "kit", "design116.py")),
            "step2a_C_prepare_clinc150.py": sha256_file(os.path.join(ROOT, "scripts", "v11_6", "step2a_C_prepare_clinc150.py")),
            "step2b_C_extract_train_and_preflight.py": sha256_file(os.path.abspath(__file__)),
        },
    }
    rl_path = os.path.join(LOCK_DIR, "run_lock.json")
    with open(rl_path, "w", encoding="utf-8") as f:
        json.dump(run_lock, f, indent=2, ensure_ascii=False)
    rl_sha = sha256_file(rl_path)

    receipt_path = os.path.join(LOCK_DIR, "run_lock_receipt.txt")
    with open(receipt_path, "w", encoding="utf-8") as f:
        f.write(f"V11.6 RUN LOCK RECEIPT\n")
        f.write(f"UTC: {run_lock['locked_utc']}\n")
        f.write(f"PANEL: {locked_panel} ({len(locked_names)} models)\n")
        f.write(f"run_lock.json SHA256: {rl_sha}\n")
        f.write(f"TEST ACCESSED: False\n")

    print(f"[RUN-LOCK] Saved {rl_path} (SHA256={rl_sha})", flush=True)
    print(f"DONE Step 2b in {time.perf_counter()-t0_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
