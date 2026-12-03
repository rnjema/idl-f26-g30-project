# Exposure statement — B-crop-vitb16-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:14:35 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-B-crop-vitb16-s0` id `a8kbh0uk`).
- **Configuration:** frozen in `readout_config_B-crop-vitb16-s0.json` (sha256 `9d9110cae1b079ecf9e46918a568c57503cf9ed70413df6ae6f3a0006e70ff22`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/B-crop-vitb16-s0.csv`); the checkpoint is `cropclip-model-B-crop-vitb16-s0:v0` (file sha256
  `ee2c64f1fd36794b56f3271c36bf81c66445d6681e17168d8f3d8a297e8c1ef2`), its best epoch (10) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-B-crop-vitb16-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 52.58 · +LA
  52.58 · +LA+burst 53.85 (day 54.22,
  IR 52.61) · ID test (+LA+burst) 60.24.
