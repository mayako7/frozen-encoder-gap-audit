from pathlib import Path
"""
V11.7 Step 1: Extract Embeddings for Locked Contemporary Models (GPU) + Parallel CPU F/T Fitting
- Reuses EXACT locked 24-episode R_tr / R_va / R_full indices from V11.5 (Banking77, MassiveIntent, Emotion)
  and V11.6 (CLINC150). NEVER resamples!
- Extracts embeddings sequentially on GPU (with strict FP32 + 2-Dense modules.json for EmbeddingGemma,
  left-padding last-token + L2 for Qwen3, CLS + L2 for BGE-M3, masked mean + L2 for E5-instruct),
  logging exact truncation counts, norm stats, and timing.
- Overlaps 6-worker CPU F/T fitting (OMP=OPENBLAS=MKL=1) with GPU extraction of subsequent models.
- Atomic checkpointing per (model, task, episode).
- Verifies 100% exact reproduction of historical anchor (mpnet_base, gtr_t5_base) spot-checks.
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

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
LOCK_DIR = os.path.join(ROOT, "outputs", "v11_7", "00_lock")
EMB_DIR = os.path.join(ROOT, "data", "raw", "v11_7", "embs")
OUT_DIR = os.path.join(ROOT, "outputs", "v11_7")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(EMB_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

TASKS = ["Banking77", "MassiveIntent", "CLINC150", "Emotion"]
USER_C = (0.01, 0.1, 1.0, 10.0, 100.0)
N_WORKERS = 6
MAX_LEN = 512


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_task_raw(task):
    if task == "Banking77":
        bdir = os.path.join(ROOT, "data", "raw", "v10", "banking77")
        df_tr = pd.read_csv(os.path.join(bdir, "train.csv"))
        df_te = pd.read_csv(os.path.join(bdir, "test.csv"))
        cats = sorted(df_tr["category"].unique())
        c2i = {c: i for i, c in enumerate(cats)}
        return (
            df_tr["text"].astype(str).tolist(),
            df_tr["category"].map(c2i).to_numpy(np.int64),
            df_te["text"].astype(str).tolist(),
            df_te["category"].map(c2i).to_numpy(np.int64),
        )
    elif task in ("MassiveIntent", "Emotion"):
        tfull = f"{task}Classification"
        ddir = os.path.join(ROOT, "data", "raw", "v10_3", "mteb_datasets", tfull)
        df_tr = pd.read_parquet(os.path.join(ddir, "train.parquet"))
        df_te = pd.read_parquet(os.path.join(ddir, "test.parquet"))
        return (
            df_tr["text"].astype(str).tolist(),
            df_tr["label"].to_numpy(np.int64),
            df_te["text"].astype(str).tolist(),
            df_te["label"].to_numpy(np.int64),
        )
    elif task == "CLINC150":
        ddir = os.path.join(ROOT, "data", "raw", "v11_6", "clinc150")
        df_tr = pd.read_parquet(os.path.join(ddir, "train_clean.parquet"))
        df_te = pd.read_parquet(os.path.join(ddir, "test_official.parquet"))
        return (
            df_tr["text"].astype(str).tolist(),
            df_tr["label"].to_numpy(np.int64),
            df_te["text"].astype(str).tolist(),
            df_te["label"].to_numpy(np.int64),
        )
    raise ValueError(task)


def load_R_indices(task):
    if task in ("Banking77", "MassiveIntent", "Emotion"):
        d = np.load(os.path.join(ROOT, "outputs", "v11_5", "B_dev", "b_dev_deploy_R_indices.npz"), allow_pickle=False)
        R_tr = [d[f"{task}__ep{e}_tr"].astype(np.int64) for e in range(24)]
        R_va = [d[f"{task}__ep{e}_va"].astype(np.int64) for e in range(24)]
        R_full = [np.concatenate([R_tr[e], R_va[e]]) for e in range(24)]
        return R_tr, R_va, R_full
    elif task == "CLINC150":
        d = np.load(os.path.join(ROOT, "outputs", "v11_6", "C_external", "c_dev_deploy_R_indices.npz"), allow_pickle=False)
        return [d["R_tr"][e] for e in range(24)], [d["R_va"][e] for e in range(24)], [d["R_full"][e] for e in range(24)]
    raise ValueError(task)


def load_dense_module(mod_dir, device, dtype):
    import torch
    cfg_p = os.path.join(mod_dir, "config.json")
    with open(cfg_p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    st_p = os.path.join(mod_dir, "model.safetensors")
    bin_p = os.path.join(mod_dir, "pytorch_model.bin")
    if os.path.exists(st_p):
        from safetensors.torch import load_file
        sd = load_file(st_p)
    else:
        sd = torch.load(bin_p, map_location="cpu", weights_only=True)
    w = sd["linear.weight"].to(device=device, dtype=dtype)
    b = sd["linear.bias"].to(device=device, dtype=dtype) if "linear.bias" in sd else None
    act = cfg.get("activation_function", "torch.nn.modules.linear.Identity")
    return w, b, act


def format_texts(short_name, texts, task_desc):
    if short_name == "qwen3_emb_06b":
        return [f"Instruct: {task_desc}\nQuery:{t}" for t in texts]
    elif short_name == "e5_large_instruct":
        return [f"Instruct: {task_desc}\nQuery: {t}" for t in texts]
    elif short_name == "embeddinggemma_300m":
        return [f"task: classification | query: {t}" for t in texts]
    elif short_name == "jina_v5_nano_clf":
        return [f"Document: {t}" for t in texts]
    elif short_name in ("bge_m3", "arctic_embed_l_v2"):
        return list(texts)
    raise ValueError(short_name)


def extract_model_all_tasks(mname, ldir, task_descs, task_data_map):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel

    # Check if all 4 tasks already extracted
    all_cached = all(
        os.path.exists(os.path.join(EMB_DIR, f"{mname}__{t}_train.npy")) and
        os.path.exists(os.path.join(EMB_DIR, f"{mname}__{t}_test.npy")) and
        os.path.exists(os.path.join(EMB_DIR, f"{mname}__{t}_meta.json"))
        for t in TASKS
    )
    if all_cached:
        print(f"  [EMB-CACHED] {mname} all 4 tasks already extracted.", flush=True)
        return [json.load(open(os.path.join(EMB_DIR, f"{mname}__{t}_meta.json"), "r", encoding="utf-8")) for t in TASKS]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_load0 = time.perf_counter()
    dense_layers = []
    if mname == "qwen3_emb_06b":
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, dtype=torch.float16).to(device).eval()
        bs = 32
        dtype_exec = "float16_gpu_float32_pool"
    elif mname == "embeddinggemma_300m":
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True)
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, dtype=torch.float32).to(device).eval()
        with open(os.path.join(ldir, "modules.json"), "r", encoding="utf-8") as f:
            mods_spec = json.load(f)
        for ms in mods_spec:
            if "Dense" in ms.get("type", ""):
                dense_layers.append(load_dense_module(os.path.join(ldir, ms["path"]), device, torch.float32))
        bs = 32
        dtype_exec = "float32_strict"
    elif mname == "jina_v5_nano_clf":
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True, trust_remote_code=True)
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, trust_remote_code=True, dtype=torch.float32).to(device).eval()
        bs = 32
        dtype_exec = "float32_strict"
    else:
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True)
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, dtype=torch.float16).to(device).eval()
        bs = 32
        dtype_exec = "float16_gpu_float32_pool"
    print(f"  [GPU-LOAD] {mname} loaded in {time.perf_counter()-t_load0:.1f}s ({dtype_exec}, dense={len(dense_layers)})", flush=True)

    @torch.no_grad()
    def encode_list(texts, task_desc):
        formatted = format_texts(mname, texts, task_desc)
        vecs = []
        trunc = 0
        for i in range(0, len(formatted), bs):
            sub = formatted[i:i+bs]
            inp = tok(sub, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            trunc += int((inp["attention_mask"].sum(dim=1) >= MAX_LEN).sum().item())
            out = mod(**inp)
            hs = out.last_hidden_state.float()
            mask = inp["attention_mask"]
            if mname in ("qwen3_emb_06b", "jina_v5_nano_clf"):
                left_padding = (mask[:, -1].sum() == mask.shape[0]) and (mask[:, 0].sum() < mask.shape[0])
                if left_padding:
                    emb = hs[:, -1]
                else:
                    seq_lens = mask.sum(dim=1) - 1
                    emb = hs[torch.arange(hs.shape[0], device=hs.device), seq_lens]
                emb = F.normalize(emb, p=2, dim=1)
            elif mname == "embeddinggemma_300m":
                mf = mask.unsqueeze(-1).float()
                emb = (hs * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9)
                for w, b, act in dense_layers:
                    emb = F.linear(emb, w, b)
                    if "Tanh" in act:
                        emb = torch.tanh(emb)
                    elif "ReLU" in act:
                        emb = F.relu(emb)
                    elif "GELU" in act:
                        emb = F.gelu(emb)
                emb = F.normalize(emb, p=2, dim=1)
            elif mname in ("bge_m3", "arctic_embed_l_v2"):
                emb = F.normalize(hs[:, 0], p=2, dim=1)
            elif mname == "e5_large_instruct":
                mf = mask.unsqueeze(-1).float()
                emb = (hs * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9)
                emb = F.normalize(emb, p=2, dim=1)
            vecs.append(emb.cpu().numpy().astype(np.float32))
        return np.vstack(vecs), trunc

    metas = []
    for task in TASKS:
        tr_p = os.path.join(EMB_DIR, f"{mname}__{task}_train.npy")
        te_p = os.path.join(EMB_DIR, f"{mname}__{task}_test.npy")
        mt_p = os.path.join(EMB_DIR, f"{mname}__{task}_meta.json")
        if os.path.exists(tr_p) and os.path.exists(te_p) and os.path.exists(mt_p):
            metas.append(json.load(open(mt_p, "r", encoding="utf-8")))
            continue
        texts_tr, _, texts_te, _ = task_data_map[task]
        t0 = time.perf_counter()
        Xtr, trunc_tr = encode_list(texts_tr, task_descs[task])
        Xte, trunc_te = encode_list(texts_te, task_descs[task])
        dt = time.perf_counter() - t0
        assert np.isfinite(Xtr).all() and np.isfinite(Xte).all()
        np.save(tr_p, Xtr)
        np.save(te_p, Xte)
        n_tr = np.linalg.norm(Xtr.astype(np.float64), axis=1)
        n_te = np.linalg.norm(Xte.astype(np.float64), axis=1)
        meta = {
            "model": mname, "task": task, "dim": int(Xtr.shape[1]),
            "dtype_exec": dtype_exec, "max_length": MAX_LEN,
            "n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0]),
            "trunc_train": int(trunc_tr), "trunc_test": int(trunc_te),
            "trunc_rate_pct": round(100.0 * (trunc_tr + trunc_te) / (len(texts_tr) + len(texts_te)), 4),
            "rms_train": round(float(np.sqrt(np.mean(n_tr ** 2))), 6),
            "rms_test": round(float(np.sqrt(np.mean(n_te ** 2))), 6),
            "extract_wall_s": round(dt, 2),
            "train_sha256": sha256_file(tr_p), "test_sha256": sha256_file(te_p),
        }
        with open(mt_p, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        metas.append(meta)
        print(f"    [EMB] {mname:20s} | {task:14s} | shape={Xtr.shape}/{Xte.shape} | rms={meta['rms_train']:.4f} | trunc={trunc_tr}+{trunc_te} | {dt:.1f}s", flush=True)

    del mod
    if device == "cuda":
        torch.cuda.empty_cache()
    return metas


def _fit_lr(Xtr, ytr, C):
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
    return clf, w2, w5, time.process_time() - tc0


def _fit_model_task_worker(args):
    """Run all 24 episodes for ONE (model, task) pair with per-episode atomic checkpoints."""
    mname, task, y_tr, y_te, R_tr_list, R_va_list, R_full_list = args
    tr_p = os.path.join(EMB_DIR, f"{mname}__{task}_train.npy")
    te_p = os.path.join(EMB_DIR, f"{mname}__{task}_test.npy")
    Xtr_all = np.load(tr_p).astype(np.float64)
    Xte = np.load(te_p).astype(np.float64)

    t0 = time.perf_counter()
    tot_w2, tot_w5, tot_cpu, n_cached = 0, 0, 0.0, 0
    for e in range(24):
        ckpt_p = os.path.join(CKPT_DIR, f"{mname}__{task}__ep{e:02d}.npz")
        if os.path.exists(ckpt_p):
            d = np.load(ckpt_p, allow_pickle=False)
            tot_w2 += int(d["w2_tot"])
            tot_w5 += int(d["w5_tot"])
            tot_cpu += float(d["cpu_tot"])
            n_cached += 1
            continue
        r_tr, r_va, r_full = R_tr_list[e], R_va_list[e], R_full_list[e]
        # User F: C=1.0 on R_full
        clf_F, fw2, fw5, fcpu = _fit_lr(Xtr_all[r_full], y_tr[r_full], 1.0)
        corr_F = (clf_F.predict(Xte) == y_te).astype(np.uint8)

        # User T: tune USER_C on R_tr/R_va (ties -> smallest C)
        best_acc = -1.0
        best_c = USER_C[0]
        tw2, tw5, tcpu = 0, 0, 0.0
        va_accs = np.zeros(len(USER_C), dtype=np.float64)
        for ci, C in enumerate(USER_C):
            clf_c, cw2, cw5, ccpu = _fit_lr(Xtr_all[r_tr], y_tr[r_tr], C)
            tw2 += cw2
            tw5 += cw5
            tcpu += ccpu
            acc = float(np.mean(clf_c.predict(Xtr_all[r_va]) == y_tr[r_va]))
            va_accs[ci] = acc
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_c = C

        if abs(best_c - 1.0) < 1e-12:
            reused = 1
            corr_T = corr_F.copy()
            tfw2, tfw5, tfcpu = 0, 0, 0.0
        else:
            reused = 0
            clf_T, tfw2, tfw5, tfcpu = _fit_lr(Xtr_all[r_full], y_tr[r_full], best_c)
            corr_T = (clf_T.predict(Xte) == y_te).astype(np.uint8)

        w2_e = fw2 + tw2 + tfw2
        w5_e = fw5 + tw5 + tfw5
        cpu_e = fcpu + tcpu + tfcpu
        tot_w2 += w2_e
        tot_w5 += w5_e
        tot_cpu += cpu_e

        tmp_p = ckpt_p + ".tmp.npz"
        np.savez(
            tmp_p,
            corr_F=corr_F, corr_T=corr_T,
            chosen_C=np.float64(best_c), reused_F=np.int8(reused),
            va_accs=va_accs, w2_tot=np.int32(w2_e), w5_tot=np.int32(w5_e),
            cpu_tot=np.float64(cpu_e),
        )
        os.replace(tmp_p, ckpt_p)

    del Xtr_all, Xte
    return {
        "model": mname, "task": task,
        "wall_s": round(time.perf_counter() - t0, 2),
        "cpu_s": round(tot_cpu, 2),
        "w2": tot_w2, "w5": tot_w5, "cached_eps": n_cached,
    }


def verify_historical_anchors(task_data_map, task_R_map):
    """Spot-check ep=0 on each task for mpnet_base & gtr_t5_base to confirm 100% alignment with V11.5/V11.6."""
    d5_in = np.load(os.path.join(ROOT, "outputs", "v11_5", "C_deploy", "deploy_input.npz"), allow_pickle=False)
    d5_ex = np.load(os.path.join(ROOT, "outputs", "v11_5", "C_deploy", "deploy_extra_fixed_and_vis.npz"), allow_pickle=False)
    d6_in = np.load(os.path.join(ROOT, "outputs", "v11_6", "C_external", "input.npz"), allow_pickle=False)

    v115_tidx = {"Banking77": 1, "Emotion": 2, "MassiveIntent": 5}
    v115_midx = {"mpnet_base": 0, "gtr_t5_base": 4}
    v116_midx = {"mpnet_base": 5, "gtr_t5_base": 3}

    for task in TASKS:
        _, y_tr, _, y_te = task_data_map[task]
        R_tr_l, R_va_l, R_full_l = task_R_map[task]
        for m in ("mpnet_base", "gtr_t5_base"):
            if task == "CLINC150":
                Xtr = np.load(os.path.join(ROOT, "data/raw/v11_6/clinc150/embs_train", f"{m}_train.npy")).astype(np.float64)
                Xte = np.load(os.path.join(ROOT, "data/raw/v11_6/clinc150/embs_test", f"{m}_test.npy")).astype(np.float64)
                ref_F = d6_in["correct"][0, 0, v116_midx[m]]
            else:
                tfull = f"{task}Classification"
                tr_cands = [
                    os.path.join(ROOT, "data/raw/v10_4/mteb_embs", tfull, f"{m}_train.npy"),
                    os.path.join(ROOT, "data/raw/v10_3/mteb_embs", tfull, f"{m}_train.npy"),
                    os.path.join(ROOT, "data/raw/v10_2/mteb_banking77_embs", f"{m}_train.npy"),
                ]
                te_cands = [p.replace("_train.npy", "_test.npy") for p in tr_cands]
                tr_p, te_p = next((a, b) for a, b in zip(tr_cands, te_cands) if os.path.exists(a) and os.path.exists(b))
                Xtr = np.load(tr_p).astype(np.float64)
                Xte = np.load(te_p).astype(np.float64)
                ref_F = d5_ex[f"y_fixed_{v115_tidx[task]}"][0, v115_midx[m]]
            clf_F, _, _, _ = _fit_lr(Xtr[R_full_l[0]], y_tr[R_full_l[0]], 1.0)
            got_F = (clf_F.predict(Xte) == y_te).astype(np.uint8)
            diffs = int(np.sum(got_F != ref_F))
            assert diffs == 0, f"Anchor spot-check MISMATCH on {task}/{m}: {diffs} diffs!"
    print("[ANCHOR-QC] PASS: All 8 (task x anchor) ep=0 spot-checks match V11.5/V11.6 with 0/N diffs!", flush=True)


def main():
    t0_all = time.perf_counter()
    with open(os.path.join(LOCK_DIR, "v11_7_protocol_lock.json"), "r", encoding="utf-8") as f:
        lock = json.load(f)
    new_models = lock["new_models_locked"]
    task_descs = lock["task_descriptions"]
    print(f"=== V11.7 STEP 1: GPU EXTRACTION + PARALLEL CPU F/T FITTING ({new_models}) ===", flush=True)

    task_data_map = {t: load_task_raw(t) for t in TASKS}
    task_R_map = {t: load_R_indices(t) for t in TASKS}

    # Verify historical anchors align 100% before fitting
    verify_historical_anchors(task_data_map, task_R_map)

    all_emb_metas = []
    fit_futs = []
    fit_results = []

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for m_idx, mname in enumerate(new_models):
            ldir = lock["models_preflight"][mname]["local_dir"]
            print(f"\n[STAGE GPU {m_idx+1}/{len(new_models)}] Extracting {mname} across 4 tasks...", flush=True)
            metas = extract_model_all_tasks(mname, ldir, task_descs, task_data_map)
            all_emb_metas.extend(metas)

            # Immediately enqueue all 4 tasks of this model to CPU workers in parallel with next GPU model!
            for task in TASKS:
                _, y_tr, _, y_te = task_data_map[task]
                R_tr_l, R_va_l, R_full_l = task_R_map[task]
                fut = ex.submit(_fit_model_task_worker, (mname, task, y_tr, y_te, R_tr_l, R_va_l, R_full_l))
                fit_futs.append(fut)

            # Poll any already-finished CPU futures to print real-time progress
            done_now = [f for f in fit_futs if f.done()]
            for f in done_now:
                fit_futs.remove(f)
                r = f.result()
                fit_results.append(r)
                print(f"  [CPU-DONE {len(fit_results):2d}/16] {r['model']:20s} | {r['task']:14s} | wall={r['wall_s']:6.1f}s | cpu={r['cpu_s']:6.1f}s | w2={r['w2']} w5={r['w5']}", flush=True)

        # Wait for all remaining CPU futures
        for f in as_completed(fit_futs):
            r = f.result()
            fit_results.append(r)
            el = (time.perf_counter() - t0_all) / 60.0
            print(f"  [CPU-DONE {len(fit_results):2d}/16] {r['model']:20s} | {r['task']:14s} | wall={r['wall_s']:6.1f}s | cpu={r['cpu_s']:6.1f}s | w2={r['w2']} w5={r['w5']} | total_el={el:.1f}m", flush=True)

    pd.DataFrame(all_emb_metas).to_csv(os.path.join(OUT_DIR, "v11_7_embedding_qc_raw.csv"), index=False)
    pd.DataFrame(fit_results).to_csv(os.path.join(OUT_DIR, "v11_7_fit_timing_summary.csv"), index=False)
    print(f"\nDONE V11.7 STEP 1 in {(time.perf_counter()-t0_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
