# Stable rankings can conceal changes in the performance gaps between frozen encoders

Analysis code, figure scripts and standalone Source Data spreadsheets accompanying the manuscript *"Stable rankings can conceal changes in the performance gaps between frozen encoders"* (Ziang Xu and Peng Cheng).

Archived prediction arrays, protocol lock receipts and figures are hosted on Zenodo: https://doi.org/10.5281/zenodo.25321664.

## Repository layout

```text
.
├── code/
│   ├── audit_420_pairs/         # Simultaneous 95% intervals across 420 pairs and split-half checks
│   ├── clinc150_external/       # Prespecified CLINC150 D ⊥ R pipeline (design116.py) and QC scripts
│   ├── scale_swap/              # MassiveIntent scale-exchange intervention and compensation checks
│   ├── contemporary_2024_2026/  # 2024-2026 text encoder validation (BGE-M3, Qwen3, EmbeddingGemma, Jina v5)
│   ├── main_figures/            # Plotting scripts (build_6fig_part1.py, build_6fig_part2.py) and figure CSVs
│   └── source_data_and_figures/ # Source Data .xlsx builders and Extended Data Figs. 1-6 script
├── source_data/                 # Standalone Excel Source Data for Main Figs. 1-6 and Extended Data Figs. 1-6
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Quick checks (CPU only)

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the unit tests for the locked CLINC150 evaluation design:

```bash
python -B code/clinc150_external/test116.py
```

Reproduce the primary CLINC150 prespecified table (`J = +0.159 pp`, 95% CI `[0.071, 0.267]`) using `predictions_npz/CLINC150_input.npz` from the Zenodo archive:

```bash
python -B code/clinc150_external/design116.py CLINC150_input.npz out_clinc150
```

Regenerate Extended Data Figs. 1-6 from the Excel Source Data workbooks:

```bash
python -B code/source_data_and_figures/render_extended_data_figs.py
```

## Environment notes

- Tested with Python 3.10 on a single NVIDIA RTX 2080 Ti (11 GB) and a 10-core CPU using 6 worker processes with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
- Wall-clock runtime was approximately 2.1 h for the 10-encoder CLINC150 external validation (8,640 development fits and 1,660 downstream fits) and 20 min for the 2024-2026 contemporary text panel.
- Compact per-item prediction matrices (`uint8` `.npz` files) and SHA-256 lock receipts are archived at https://doi.org/10.5281/zenodo.25321664.

## Licence

Code is released under the MIT Licence (`LICENSE`). Source Data tables are released under CC-BY-4.0. Pretrained model checkpoints and benchmark datasets remain governed by their original licences.
