from pathlib import Path
"""
V11.7 Step 0: Download 4 Contemporary Embedding Models + Engineering Preflight + Protocol Lock
Models:
  1. qwen3_emb_06b      : Qwen/Qwen3-Embedding-0.6B (1024, last non-padding token + L2, left-padding)
  2. embeddinggemma_300m: google/embeddinggemma-300m (768, FP32, official full SentenceTransformer modules.json incl. 2 Dense + L2)
     [Pre-locked fallback if EmbeddingGemma unavailable/defective BEFORE seeing any results: Snowflake/snowflake-arctic-embed-l-v2.0]
  3. bge_m3             : BAAI/bge-m3 (1024, dense CLS + L2, no instruction)
  4. e5_large_instruct  : intfloat/multilingual-e5-large-instruct (1024, masked mean + L2, official E5 task instruct)
Anchors (read-only cached):
  5. mpnet_base (768)
  6. gtr_t5_base (768)
"""
import os
import sys
import json
import time
import hashlib
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
MODEL_ROOT = os.path.join(ROOT, "data", "raw", "v11_7", "models")
LOCK_DIR = os.path.join(ROOT, "outputs", "v11_7", "00_lock")
os.makedirs(MODEL_ROOT, exist_ok=True)
os.makedirs(LOCK_DIR, exist_ok=True)

TASK_DESCRIPTIONS = {
    "Banking77": "Given a online banking query, find the corresponding intents",
    "MassiveIntent": "Given a user utterance as query, find the user intents",
    "Emotion": "Classify the emotion expressed in the given Twitter message into one of the six emotions: anger, fear, joy, love, sadness, and surprise",
    "CLINC150": "Classify the intent of the given user utterance.",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_ms(repo_id, local_dir):
    from modelscope.hub.snapshot_download import snapshot_download
    print(f"  [DL-MS] Downloading {repo_id} -> {local_dir} ...", flush=True)
    # Ignore huge unused onnx/openvino/flax/tf/rust files if present
    ignore = ["*.onnx", "*.onnx_data", "*.msgpack", "*.h5", "*.ot", "*.gguf", "onnx/*", "openvino/*", "gguf/*"]
    snapshot_download(model_id=repo_id, local_dir=local_dir, ignore_patterns=ignore)
    return local_dir


def download_hf(repo_id, local_dir):
    from huggingface_hub import snapshot_download
    print(f"  [DL-HF] Downloading {repo_id} -> {local_dir} ...", flush=True)
    ignore = ["*.onnx", "*.onnx_data", "*.msgpack", "*.h5", "*.ot", "onnx/*", "openvino/*", "imgs/*"]
    snapshot_download(repo_id=repo_id, local_dir=local_dir, ignore_patterns=ignore)
    return local_dir


def ensure_model(short_name, ms_id, hf_id):
    ldir = os.path.join(MODEL_ROOT, short_name)
    cfg = os.path.join(ldir, "config.json")
    if os.path.exists(cfg):
        print(f"  [CACHED] {short_name} already at {ldir}", flush=True)
        return ldir, "cached"
    os.makedirs(ldir, exist_ok=True)
    if ms_id:
        try:
            download_ms(ms_id, ldir)
            if os.path.exists(cfg):
                return ldir, f"modelscope:{ms_id}"
        except Exception as e:
            print(f"  [WARN] ModelScope failed for {short_name}: {e}", flush=True)
    if hf_id:
        try:
            download_hf(hf_id, ldir)
            if os.path.exists(cfg):
                return ldir, f"huggingface:{hf_id}"
        except Exception as e:
            print(f"  [WARN] HuggingFace failed for {short_name}: {e}", flush=True)
    return None, "failed"


def load_dense_module(mod_dir, device, dtype):
    """Load a SentenceTransformer Dense layer (supports safetensors or pytorch_model.bin)."""
    cfg_p = os.path.join(mod_dir, "config.json")
    with open(cfg_p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    st_p = os.path.join(mod_dir, "model.safetensors")
    bin_p = os.path.join(mod_dir, "pytorch_model.bin")
    if os.path.exists(st_p):
        from safetensors.torch import load_file
        sd = load_file(st_p)
    elif os.path.exists(bin_p):
        sd = torch.load(bin_p, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No weights in {mod_dir}")
    w = sd["linear.weight"].to(device=device, dtype=dtype)
    b = sd["linear.bias"].to(device=device, dtype=dtype) if "linear.bias" in sd else None
    act = cfg.get("activation_function", "torch.nn.modules.linear.Identity")
    return w, b, act, cfg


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


@torch.no_grad()
def preflight_encode(short_name, ldir, texts, task_desc, bs=16, max_len=512):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    formatted = format_texts(short_name, texts, task_desc)

    if short_name == "qwen3_emb_06b":
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, dtype=torch.float16).to(device).eval()
        dtype_str = "float16_gpu_float32_pool"
        dense_layers = []
    elif short_name == "embeddinggemma_300m":
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True)
        # Official EmbeddingGemma MUST run in FP32 on RTX 2080 Ti (no FP16!)
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, dtype=torch.float32).to(device).eval()
        dtype_str = "float32_strict"
        # Inspect modules.json and load all Dense modules sequentially!
        mods_p = os.path.join(ldir, "modules.json")
        assert os.path.exists(mods_p), "Missing modules.json in embeddinggemma_300m!"
        with open(mods_p, "r", encoding="utf-8") as f:
            mods_spec = json.load(f)
        dense_layers = []
        for ms in mods_spec:
            if "Dense" in ms.get("type", ""):
                d_dir = os.path.join(ldir, ms["path"])
                dense_layers.append(load_dense_module(d_dir, device, torch.float32))
        print(f"    [GEMMA-MODULES] Loaded {len(dense_layers)} Dense layers from modules.json: {[m['type'] for m in mods_spec]}", flush=True)
        assert len(dense_layers) >= 2, f"Expected 2 Dense layers in EmbeddingGemma, got {len(dense_layers)}"
    elif short_name == "jina_v5_nano_clf":
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True, trust_remote_code=True)
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, trust_remote_code=True, dtype=torch.float32).to(device).eval()
        dtype_str = "float32_strict"
        dense_layers = []
    elif short_name in ("bge_m3", "e5_large_instruct", "arctic_embed_l_v2"):
        tok = AutoTokenizer.from_pretrained(ldir, local_files_only=True)
        mod = AutoModel.from_pretrained(ldir, local_files_only=True, dtype=torch.float16).to(device).eval()
        dtype_str = "float16_gpu_float32_pool"
        dense_layers = []
    else:
        raise ValueError(short_name)

    def run_batches(batch_sz):
        vecs = []
        trunc_cnt = 0
        for i in range(0, len(formatted), batch_sz):
            sub = formatted[i:i+batch_sz]
            inp = tok(sub, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            # Check truncation
            lens = inp["attention_mask"].sum(dim=1)
            trunc_cnt += int((lens >= max_len).sum().item())
            out = mod(**inp)
            hs = out.last_hidden_state.float()
            mask = inp["attention_mask"]
            if short_name in ("qwen3_emb_06b", "jina_v5_nano_clf"):
                # Official last_token_pool (works for both left and right padding!)
                left_padding = (mask[:, -1].sum() == mask.shape[0]) and (mask[:, 0].sum() < mask.shape[0])
                if left_padding:
                    emb = hs[:, -1]
                else:
                    seq_lens = mask.sum(dim=1) - 1
                    emb = hs[torch.arange(hs.shape[0], device=hs.device), seq_lens]
                emb = F.normalize(emb, p=2, dim=1)
            elif short_name == "embeddinggemma_300m":
                m_f = mask.unsqueeze(-1).float()
                emb = (hs * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1e-9)
                for w, b, act, _ in dense_layers:
                    emb = F.linear(emb, w, b)
                    if "Tanh" in act:
                        emb = torch.tanh(emb)
                    elif "ReLU" in act:
                        emb = F.relu(emb)
                    elif "GELU" in act:
                        emb = F.gelu(emb)
                emb = F.normalize(emb, p=2, dim=1)
            elif short_name in ("bge_m3", "arctic_embed_l_v2"):
                emb = F.normalize(hs[:, 0], p=2, dim=1)
            elif short_name == "e5_large_instruct":
                m_f = mask.unsqueeze(-1).float()
                emb = (hs * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1e-9)
                emb = F.normalize(emb, p=2, dim=1)
            vecs.append(emb.cpu().numpy().astype(np.float32))
        return np.vstack(vecs), trunc_cnt

    t0 = time.perf_counter()
    v16, tr16 = run_batches(bs)
    dt16 = time.perf_counter() - t0
    v1, _ = run_batches(1)

    max_abs = float(np.max(np.abs(v16 - v1)))
    cos_min = float(np.min(np.sum(v16 * v1, axis=1) / (np.linalg.norm(v16, axis=1) * np.linalg.norm(v1, axis=1))))
    norms = np.linalg.norm(v16.astype(np.float64), axis=1)
    finite = bool(np.isfinite(v16).all())

    del mod
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "dim": int(v16.shape[1]),
        "dtype_exec": dtype_str,
        "finite": finite,
        "norm_min": round(float(norms.min()), 6),
        "norm_mean": round(float(norms.mean()), 6),
        "norm_max": round(float(norms.max()), 6),
        "bs1_vs_bs16_max_abs": round(max_abs, 6),
        "bs1_vs_bs16_min_cos": round(cos_min, 7),
        "preflight_16_wall_s": round(dt16, 3),
        "n_dense_layers": len(dense_layers),
        "tokenizer_class": type(tok).__name__,
    }


def main():
    print("=== V11.7 STEP 0: DOWNLOAD & ENGINEERING PREFLIGHT ===", flush=True)
    # 16 sample sentences (synthetic/generic utterances, NO labels, NO test scores)
    sample_16 = [
        "How do I cancel my card?",
        "Transfer money to my savings account please",
        "Set an alarm for seven tomorrow morning",
        "What is the weather in Chicago right now?",
        "I am feeling so grateful and happy today",
        "Why was my wire transfer declined twice?",
        "Book a table for two at an Italian restaurant",
        "Play some relaxing jazz music on the speaker",
        "Can I increase my daily ATM withdrawal limit?",
        "I feel worried about the exam next week",
        "Where is the nearest branch to downtown?",
        "Remind me to pay the electricity bill tonight",
        "Tell me a joke about programmers",
        "My debit card never arrived in the mail",
        "How much balance do I have left on checking?",
        "Turn off all the living room lights right now",
    ]

    targets = [
        ("bge_m3", "BAAI/bge-m3", "BAAI/bge-m3", 1024),
        ("qwen3_emb_06b", "Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B", 1024),
        ("embeddinggemma_300m", "google/embeddinggemma-300m", None, 768),
        ("jina_v5_nano_clf", "jinaai/jina-embeddings-v5-text-nano-classification", "jinaai/jina-embeddings-v5-text-nano-classification", 768),
    ]

    active_models = []
    model_records = {}
    fallback_used = None

    for sname, ms_id, hf_id, exp_dim in targets:
        print(f"\n[MODEL] Preparing {sname} (exp_dim={exp_dim}) ...", flush=True)
        ldir, src = ensure_model(sname, ms_id, hf_id)
        ok = False
        err_msg = None
        if ldir is not None:
            try:
                pf = preflight_encode(sname, ldir, sample_16, TASK_DESCRIPTIONS["Banking77"])
                assert pf["dim"] == exp_dim, f"Dim mismatch: {pf['dim']} != {exp_dim}"
                assert pf["finite"], "Non-finite embeddings!"
                assert abs(pf["norm_mean"] - 1.0) < 1e-3, f"Norm not unit: {pf['norm_mean']}"
                assert pf["bs1_vs_bs16_min_cos"] > 0.9999, f"Batch inconsistency: {pf}"
                ok = True
                print(f"  [PASS] {sname}: dim={pf['dim']} norm={pf['norm_mean']} cos(bs1,16)={pf['bs1_vs_bs16_min_cos']} ({pf['preflight_16_wall_s']}s)", flush=True)
                cfg_sha = sha256_file(os.path.join(ldir, "config.json"))
                model_records[sname] = {"source": src, "local_dir": ldir, "config_sha256": cfg_sha, "preflight": pf}
                active_models.append(sname)
            except Exception as e:
                err_msg = f"{type(e).__name__}: {e}"
                print(f"  [FAIL] {sname} preflight error: {err_msg}", flush=True)

        if not ok and sname == "embeddinggemma_300m":
            print(f"  [FALLBACK] Switching embeddinggemma_300m -> arctic_embed_l_v2 (Snowflake/snowflake-arctic-embed-l-v2.0) BEFORE seeing any results! Reason: {err_msg or src}", flush=True)
            fallback_used = {"replaced": "embeddinggemma_300m", "with": "arctic_embed_l_v2", "reason": err_msg or src}
            ldir2, src2 = ensure_model("arctic_embed_l_v2", None, "Snowflake/snowflake-arctic-embed-l-v2.0")
            assert ldir2 is not None, "Fallback arctic_embed_l_v2 also failed to download!"
            pf2 = preflight_encode("arctic_embed_l_v2", ldir2, sample_16, TASK_DESCRIPTIONS["Banking77"])
            assert pf2["dim"] == 1024 and pf2["finite"] and pf2["bs1_vs_bs16_min_cos"] > 0.9999
            print(f"  [PASS-FALLBACK] arctic_embed_l_v2: dim={pf2['dim']} norm={pf2['norm_mean']} cos(bs1,16)={pf2['bs1_vs_bs16_min_cos']}", flush=True)
            model_records["arctic_embed_l_v2"] = {
                "source": src2, "local_dir": ldir2,
                "config_sha256": sha256_file(os.path.join(ldir2, "config.json")),
                "preflight": pf2,
            }
            active_models.append("arctic_embed_l_v2")
        elif not ok:
            raise RuntimeError(f"Required model {sname} failed: {err_msg or src}")

    # Lock protocol & R index hashes
    r_v115_p = os.path.join(ROOT, "outputs", "v11_5", "B_dev", "b_dev_deploy_R_indices.npz")
    r_v116_p = os.path.join(ROOT, "outputs", "v11_6", "C_external", "c_dev_deploy_R_indices.npz")
    lock_obj = {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "V11.7 Contemporary Text Embedding Model Validation (2024-2026: BGE-M3, Qwen3-0.6B, EmbeddingGemma-300M, Jina-v5-Nano-Clf)",
        "purposeful_task_selection": {
            "high_sensitivity_tasks": ["Banking77", "MassiveIntent", "CLINC150"],
            "low_sensitivity_control": ["Emotion"],
        },
        "new_models_locked": active_models,
        "historical_anchors": ["mpnet_base", "gtr_t5_base"],
        "full_panel_6": active_models + ["mpnet_base", "gtr_t5_base"],
        "fallback_triggered": fallback_used,
        "task_descriptions": TASK_DESCRIPTIONS,
        "prompt_templates": {
            "bge_m3": "{text} (no instruction)",
            "qwen3_emb_06b": "Instruct: {task_description}\\nQuery:{text}",
            "embeddinggemma_300m": "task: classification | query: {text}",
            "jina_v5_nano_clf": "Document: {text}",
            "arctic_embed_l_v2": "{text} (no query prefix for classification)",
        },
        "models_preflight": model_records,
        "reused_R_indices_sha256": {
            "v11_5_b_dev_deploy_R_indices.npz": sha256_file(r_v115_p),
            "v11_6_c_dev_deploy_R_indices.npz": sha256_file(r_v116_p),
        },
        "inference": {
            "USER_C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "BOOT_SEED": 1170617,
            "BOOT_REPS": 10000,
            "per_task_quantile": 0.9875,
            "bonferroni_tasks": 4,
            "global_alpha": 0.05,
        },
    }
    lock_p = os.path.join(LOCK_DIR, "v11_7_protocol_lock.json")
    with open(lock_p, "w", encoding="utf-8") as f:
        json.dump(lock_obj, f, indent=2, ensure_ascii=False)
    lsha = sha256_file(lock_p)
    with open(os.path.join(LOCK_DIR, "v11_7_lock_receipt.txt"), "w", encoding="utf-8") as f:
        f.write(f"V11.7 PROTOCOL LOCK RECEIPT\nUTC: {lock_obj['locked_utc']}\nLOCKED NEW MODELS: {active_models}\nSHA256: {lsha}\n")
    print(f"\n[V11.7-LOCK] DONE! Active new models = {active_models} | SHA256={lsha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
