# Exposure statement — B-crop-vith14-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:37:29 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-B-crop-vith14-s0` id `jfmo7hv2`).
- **Configuration:** frozen in `readout_config_B-crop-vith14-s0.json` (sha256 `f8c9795705ef53a9a6f0519943683654e28fcd29c58850ba2fa64403872f00d5`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/B-crop-vith14-s0.csv`); the checkpoint is `cropclip-model-B-crop-vith14-s0:v0` (file sha256
  `17e1e8ebf4a99e5d661b884085737369ac02379f7b9ecd39b1ae5f0e7f7f6b6f`), its best epoch (8) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-B-crop-vith14-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 57.36 · +LA
  58.24 · +LA+burst 60.38 (day 65.20,
  IR 55.98) · ID test (+LA+burst) 63.18.
