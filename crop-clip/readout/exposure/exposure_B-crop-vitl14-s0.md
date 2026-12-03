# Exposure statement — B-crop-vitl14-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:21:26 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-B-crop-vitl14-s0` id `sy9biqe6`).
- **Configuration:** frozen in `readout_config_B-crop-vitl14-s0.json` (sha256 `4bcf998e3e8bb7c304956b784a0e264c10cd62c7185792e166e8b8d1a9e3b4a5`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/B-crop-vitl14-s0.csv`); the checkpoint is `cropclip-model-B-crop-vitl14-s0:v0` (file sha256
  `fcf79c547e719ca92e3f883948e9d77e3f6c08cdecd43f3ba883286eb0c5b19c`), its best epoch (6) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-B-crop-vitl14-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 58.12 · +LA
  58.12 · +LA+burst 58.55 (day 63.32,
  IR 53.45) · ID test (+LA+burst) 64.54.
