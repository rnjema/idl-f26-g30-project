# Consolidated results ledger — Team Support Vector, iWildCam (2026-10 → 2026-12-02)

All project results in one place. **Read the lane rules first** — numbers across lanes are not
directly comparable: Lane 1 uses held-out camera slabs (V-dev/V-cal) with a pinned recipe and
preregistered decisions; Lanes 2–3 use the official OOD-val split with per-lane recipes; only
Lane 3 has touched the test set.

## Lane 1 — NCS program (V-dev/V-cal slabs · pinned WILDS recipe · preregistered)

| Experiment | Result | Verdict |
|---|---|---|
| X0 A/A noise floor (6 seeds, L1 ResNet-50, 12-epoch) | V-dev macro F1 0.344–0.376; s = 1.43, SE_AA = 1.17, **θ_eff = 2.34** | **G2 FAIL** (bar 2.0) → X0b proxy re-floor required before X2 |
| WP7 learning-rate trials (3 runs) | V-dev 0.351 / 0.372 / 0.374 | **lr multiplier ×2.0 frozen** |
| X1 slice gate (G5) | Otsu IR/day slice definition misleading across slabs | **FAIL** → pre-registered luminance-tertile fallback active |
| **X2b crop-as-augmentation** (L2 ViT-B/16, 3 full vs 3 crop-augmented, paired) | full 20.14 vs crop 11.12 V-dev mean; **Δ = −9.03 macro F1, camera-bootstrap CI [−13.2, −7.7], 0/3 seeds positive** (V-cal Δ −11.25) | **FALSIFIED** — animal-class F1 collapses (−9.7/−12.6), empty-frame F1 improves (+5.0/+1.5) |
| Camera-ID probe (all X0 runs) | 0.954–0.960 accuracy vs 0.034 chance | camera shortcut confirmed — the program's motivation |
| X0b proxy re-floor → X2 factorial (S1/S2) | — | **pending** (next program phase) |

Run-records + per-photo logits for every run: `s3://iwild-g30-908768512508/runs/x0-*`, `runs/x2b-l2-*`; local mirrors in `reports/ascollab/results/`.

## Lane 2 — Crop-CLIP regime (official OOD val · macro F1 ×100 · best epoch on val, per the lane's D7)

| Backbone | Whole photos (A) | Crops + detector-gated eval (B) | Crop gain |
|---|---|---|---|
| CLIP RN50 @ 224 (this branch, first complete pair) | 35.50 | **46.93** | **+11.4** |
| CLIP ViT-B/16 @ 224 | 41.92 | **55.79** | **+13.9** |
| CLIP ViT-L/14 @ 336 | 51.40 | **60.91** | **+9.5** |
| DFN ViT-H/14 @ 378 | — | 62.3 | — |

Zero-shot gates (no training): ViT-B whole 12.19 → crops 15.15 (night +5.2); DFN-H 20.14 →
23.71 (day +8.1). **Both GO.**
Decomposition vs the pinned recipe (~20): recipe ≈ +15; crops + detector-gated eval ≈ +11.
Detector-gated eval also fixes the empty class (predicted-empty 16% → 35% ≈ the true rate).

**External anchors (same split, zero-shot, no geofencing):**
SpeciesNet (Google; EfficientNetV2-M; 65M training images): **46.67** all-photos (rollups
counted wrong) / 60.07 mapped-subset (n = 12,410) / 71.36 strict subset (n = 7,948).
→ Our trained crop regime matches the production system on the honest all-photos scoring.
SpeciesNet's own paper: *"To Crop or Not to Crop"* (Gadot et al., IET CV 2024).

**Detector robustness (MDv6 arm, D-1 decision):** MegaDetector v6 (YOLOv9c via
PytorchWildlife) rescues only **+1.2%** of MDv5a's missed animals (1,000-image stratified
gate) — the misses are invisible animals, not detector error. MDv5a remains the production
detector; `boxes_md6.parquet` (coverage 1.0, weights sha256-pinned) banked in S3.

## Lane 3 — AutoFT / legacy (official splits; the only test-touched lane)

| Model | OOD val | OOD test |
|---|---|---|
| FLYP ViT-B/16 | 32.9 | 30.8 |
| AutoFT ViT-B/16 (paper hparams) | 39.1 | 34.8 |
| AutoFT + WiSE-FT ViT-B/16 | 40.2 | 37.1 |
| DFN ViT-H whole-image fine-tune | 50.29 | **45.75** |
| — + logit adjustment + burst averaging (post-hoc) | — | **49.21** |
| WILDS leaderboard #1 reference (ViT-L AutoFT+WiSE-FT) | — | 52.0 |

## Data assets (coverage-gated, sha256-pinned; S3 `data/interim/loop/`)

`boxes.parquet` (MDv5a; 144,770 train+val rows; coverage 1.0000) · `boxes_md6.parquet`
(MDv6; coverage 1.0000) · `crop_index.parquet` (crosscheck-v1: 72,822 crop / 71,948 full;
motorcycle class always full) · `night_flags.csv` (night = camera-clock hour ≥19 or ≤5) ·
luminance/saturation caches · 5,500-image stratified train sample + manifest · SpeciesNet
raw predictions (re-scoring is free).

## Provenance and cost

Every run: run-record JSON + per-photo logits (the program contract). Every decision and
result: `reports/ascollab/deviation_log.md` (this snapshot includes a copy). AWS gross spend
to date ≈ **$60 of the $120 credit**. Fleet: one spot GPU at a time (8-vCPU quota), g6.2xlarge
pinned for L2/crop lanes, g5.2xlarge for L1.

## Pending (as of 2026-12-02)

X0b proxy re-floor → G2 → X2 freeze → the ten-cell factorial (claims S1/S2) · the `04_eval`
post-hoc suite (burst averaging, whole⊕crop blend, empty-prior correction; ~$0, expected
+2–7) · one locked OOD-test readout per promoted arm (D7 amendment, exposure statements).
