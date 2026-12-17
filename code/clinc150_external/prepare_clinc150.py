from pathlib import Path
"""
V11.6 Module C - Step 2a: Independent CLINC150 Data Preparation Process
- Downloads official clinc/oos-eval data/data_full.json (no model loading, no predictions).
- Strictly excludes oos_train, oos_val, oos_test; verifies exact in-scope 150 classes
  (train=15,000 [100/cls], val=3,000 [20/cls], test=4,500 [30/cls]).
- Maps labels alphabetically 0..149 from train label strings.
- Deduplicates train by normalized text (" ".join(s.strip().lower().split())), keeping first occurrence,
  recording duplicate count, label conflicts, and original row indices.
- Writes train_clean.parquet, val_official.parquet, test_official.parquet, and immutable SHA256 hashes.
"""
import os
import json
import hashlib
import urllib.request
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
DATA_DIR = os.path.join(ROOT, "data", "raw", "v11_6", "clinc150")
LOCK_DIR = os.path.join(ROOT, "outputs", "v11_6", "00_lock")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOCK_DIR, exist_ok=True)

RAW_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
COMMIT_API = "https://api.github.com/repos/clinc/oos-eval/commits/master"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(s):
    return " ".join(str(s).strip().lower().split())


def main():
    raw_path = os.path.join(DATA_DIR, "data_full.json")
    commit_sha = "unknown"
    try:
        req = urllib.request.Request(COMMIT_API, headers={"User-Agent": "V11.6-Audit"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            info = json.loads(resp.read().decode("utf-8"))
            commit_sha = info.get("sha", "unknown")
    except Exception as e:
        commit_sha = f"api_unreachable ({type(e).__name__})"

    if not os.path.exists(raw_path):
        print(f"[PREP] Downloading {RAW_URL} ...", flush=True)
        req = urllib.request.Request(RAW_URL, headers={"User-Agent": "V11.6-Audit"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data_bytes = resp.read()
        with open(raw_path, "wb") as f:
            f.write(data_bytes)
        print(f"[PREP] Downloaded {len(data_bytes):,} bytes -> {raw_path}", flush=True)
    else:
        print(f"[PREP] Using existing {raw_path}", flush=True)

    raw_sha = sha256_file(raw_path)
    with open(raw_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Verify keys and exclude OOS
    expected_keys = {"train", "val", "test", "oos_train", "oos_val", "oos_test"}
    assert expected_keys.issubset(set(raw.keys())), f"Missing keys: {expected_keys - set(raw.keys())}"

    tr_raw = raw["train"]
    va_raw = raw["val"]
    te_raw = raw["test"]
    assert len(tr_raw) == 15000, f"Expected 15000 train, got {len(tr_raw)}"
    assert len(va_raw) == 3000, f"Expected 3000 val, got {len(va_raw)}"
    assert len(te_raw) == 4500, f"Expected 4500 test, got {len(te_raw)}"

    # Verify 150 in-scope classes and exact counts per class
    tr_labels = [x[1] for x in tr_raw]
    va_labels = [x[1] for x in va_raw]
    te_labels = [x[1] for x in te_raw]
    classes = sorted(set(tr_labels))
    assert len(classes) == 150, f"Expected 150 classes, got {len(classes)}"
    assert "oos" not in classes, "OOS leaked into train!"
    assert sorted(set(va_labels)) == classes, "Val classes mismatch!"
    assert sorted(set(te_labels)) == classes, "Test classes mismatch!"

    c2i = {c: i for i, c in enumerate(classes)}
    tr_counts = pd.Series(tr_labels).value_counts()
    va_counts = pd.Series(va_labels).value_counts()
    te_counts = pd.Series(te_labels).value_counts()
    assert (tr_counts == 100).all(), f"Train counts not all 100: {tr_counts.min()}..{tr_counts.max()}"
    assert (va_counts == 20).all(), f"Val counts not all 20: {va_counts.min()}..{va_counts.max()}"
    assert (te_counts == 30).all(), f"Test counts not all 30: {te_counts.min()}..{te_counts.max()}"

    # Deduplicate train by normalized text, keeping first occurrence
    seen = {}
    keep_rows = []
    n_dups = 0
    n_conflicts = 0
    conflict_examples = []
    for idx, (txt, lbl) in enumerate(tr_raw):
        nt = norm_text(txt)
        if nt in seen:
            n_dups += 1
            if seen[nt]["label_str"] != lbl:
                n_conflicts += 1
                if len(conflict_examples) < 20:
                    conflict_examples.append({
                        "norm_text": nt,
                        "first_idx": seen[nt]["orig_row_id"],
                        "first_label": seen[nt]["label_str"],
                        "dup_idx": idx,
                        "dup_label": lbl,
                    })
        else:
            rec = {
                "orig_row_id": int(idx),
                "text": str(txt),
                "norm_text": nt,
                "label_str": str(lbl),
                "label": int(c2i[lbl]),
            }
            seen[nt] = rec
            keep_rows.append(rec)

    df_tr = pd.DataFrame(keep_rows)
    min_cls_after = int(df_tr["label"].value_counts().min())
    max_cls_after = int(df_tr["label"].value_counts().max())
    assert len(df_tr["label"].unique()) == 150, "Lost a class during dedup!"
    assert min_cls_after >= 32, f"Class count after dedup too small for 16+16 split: {min_cls_after}"

    df_va = pd.DataFrame([
        {"val_id": int(i), "text": str(t), "norm_text": norm_text(t), "label_str": str(l), "label": int(c2i[l])}
        for i, (t, l) in enumerate(va_raw)
    ])
    df_te = pd.DataFrame([
        {"test_id": int(i), "text": str(t), "norm_text": norm_text(t), "label_str": str(l), "label": int(c2i[l])}
        for i, (t, l) in enumerate(te_raw)
    ])

    tr_pq = os.path.join(DATA_DIR, "train_clean.parquet")
    va_pq = os.path.join(DATA_DIR, "val_official.parquet")
    te_pq = os.path.join(DATA_DIR, "test_official.parquet")
    df_tr.to_parquet(tr_pq, index=False)
    df_va.to_parquet(va_pq, index=False)
    df_te.to_parquet(te_pq, index=False)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": "https://github.com/clinc/oos-eval",
        "source_url": RAW_URL,
        "commit_sha": commit_sha,
        "data_full_sha256": raw_sha,
        "oos_excluded": {
            "oos_train": len(raw["oos_train"]),
            "oos_val": len(raw["oos_val"]),
            "oos_test": len(raw["oos_test"]),
        },
        "in_scope_classes": 150,
        "raw_counts": {"train": 15000, "val": 3000, "test": 4500},
        "train_dedup": {
            "n_clean": int(len(df_tr)),
            "n_duplicates_dropped": int(n_dups),
            "n_label_conflicts": int(n_conflicts),
            "min_per_class_after_dedup": min_cls_after,
            "max_per_class_after_dedup": max_cls_after,
            "conflict_examples": conflict_examples,
        },
        "label_mapping_0_to_149": classes,
        "artifacts_sha256": {
            "data_full.json": raw_sha,
            "train_clean.parquet": sha256_file(tr_pq),
            "val_official.parquet": sha256_file(va_pq),
            "test_official.parquet": sha256_file(te_pq),
        },
    }
    meta_path = os.path.join(DATA_DIR, "clinc150_prep_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    hash_lines = [
        f"{raw_sha}  data/raw/v11_6/clinc150/data_full.json",
        f"{meta['artifacts_sha256']['train_clean.parquet']}  data/raw/v11_6/clinc150/train_clean.parquet",
        f"{meta['artifacts_sha256']['val_official.parquet']}  data/raw/v11_6/clinc150/val_official.parquet",
        f"{meta['artifacts_sha256']['test_official.parquet']}  data/raw/v11_6/clinc150/test_official.parquet",
        f"{sha256_file(meta_path)}  data/raw/v11_6/clinc150/clinc150_prep_meta.json",
    ]
    hash_file = os.path.join(LOCK_DIR, "clinc150_data_hashes.sha256")
    with open(hash_file, "w", encoding="utf-8") as f:
        f.write("\n".join(hash_lines) + "\n")

    print(f"[PREP] DONE! commit={commit_sha}", flush=True)
    print(f"[PREP] train_clean={len(df_tr)} (dups={n_dups}, conflicts={n_conflicts}, per_cls={min_cls_after}..{max_cls_after})", flush=True)
    print(f"[PREP] val_official={len(df_va)}, test_official={len(df_te)}", flush=True)
    print(f"[PREP] Immutable hashes -> {hash_file}", flush=True)


if __name__ == "__main__":
    main()
