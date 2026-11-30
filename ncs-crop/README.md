# ncs-crop — platform-agnostic notebooks for the crop lane

Run the WP0.5 crop recipes anywhere — **Molab, Colab, Kaggle, or a local machine** — with the
same CLIs, artifacts, and report format as the team's AWS runs. Mirrors the `crop-clip/`
notebook conventions: bootstrap cell → settings/keys cell → numbered sections → resumable
runs → one JSON summary per notebook.

## The notebooks (run in order)

| # | Notebook | What it does | Needs | Time |
|---|----------|--------------|-------|------|
| 01 | `01_boxes.ipynb` | MegaDetector v5a boxes over the images → `boxes.parquet` + coverage gate | GPU recommended (CPU ok with workers); S3 fast-path for the canonical cache | val ≈ 1–2 h GPU; full ≈ 13 h on 32 vCPU |
| 02 | `02_crop_index.ipynb` | Cross-check boxes × labels → `crop_index.parquet` (the frozen `crosscheck-v1` rules) + 2×2 table + gallery | CPU only | ~2 min |
| 03 | `03_crop_vs_full.ipynb` | The ViT-B taste-test: identical runs ± `--crop-aug`, paired team-format readout | GPU; `SMOKE=True` first | ~1.5 h/run on L4/A10G (T4 ≈ 3–4 h) |
| 04 | `04_g0_gate.ipynb` | Zero-shot GO/NO-GO gate in the team table format (no training) | any GPU (~30 min CPU) | ~3 min GPU |

Reference results (2026-11-30): G0 = **GO** (crop 15.15 vs whole 13.72 macro-F1 ×100; night
+5.2). The trained comparison (`03`) is the queued AWS block `x2b-l2-*` — running it here is
equivalent and produces the same run records.

## Conventions

- **First cell bootstraps everything**: clones/updates the team repo, downloads the public
  iWildCam v2.0 bundle if absent (~12 GB once), rebuilds `night_flags.csv` when missing
  (rule verified 2026-11-30: night = camera-clock hour ≥ 19 or ≤ 5).
- **Settings via env vars** (`NCS_SMOKE`, `NCS_SEEDS`, `NCS_LIMIT`, `NCS_WORKERS`, …) so the
  same notebook serves smoke and full runs; W&B is optional (`WANDB_API_KEY`, team server
  default) — everything is saved locally regardless.
- **Resumable**: finished images/runs are skipped on rerun; a stopped session loses at most
  one flush.
- **Protocol**: default scope is train+val; the test split is never touched (T boxes are an
  X8 step). Small team artifacts (boxes, crop index) pull from S3 when credentials exist,
  otherwise the notebooks regenerate them.
- **Summaries**: each notebook writes `<name>_summary.json` under the work dir
  (`NCS_WORK_DIR`, Colab Drive, `/kaggle/working`, or `./ncs-crop-work`).

Single-cell NCS recipes (any cell/lane on the factorial) live in
`notebooks/2.0-g30-cell-runner-colab.ipynb`; this set is the crop pipeline end to end.
