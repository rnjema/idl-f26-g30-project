# Exposure statement — A-whole-rn50-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:11:04 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-A-whole-rn50-s0` id `rmn3toum`).
- **Configuration:** frozen in `readout_config_A-whole-rn50-s0.json` (sha256 `2669b87a9ecf18847879b14c9186f7edc93f920e9ec154e7154d7533a587c117`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/A-whole-rn50-s0.csv`); the checkpoint is `cropclip-model-A-whole-rn50-s0:v0` (file sha256
  `521209175a599a24fcac5fe7f0dcf4ed2a4b9909ab8ee78181cb88cc896c22a8`), its best epoch (8) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-A-whole-rn50-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 28.80 · +LA
  28.80 · +LA+burst 29.47 (day 31.48,
  IR 28.43) · ID test (+LA+burst) 47.98.
