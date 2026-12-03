# Exposure statement — A-whole-vitb16-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:13:10 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-A-whole-vitb16-s0` id `pyn53bl3`).
- **Configuration:** frozen in `readout_config_A-whole-vitb16-s0.json` (sha256 `4f1d8814f5d1ba45a8675dbfd27ac169d8719d28ce08c6183dc819b40f4b3fc4`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/A-whole-vitb16-s0.csv`); the checkpoint is `cropclip-model-A-whole-vitb16-s0:v0` (file sha256
  `ecacec1dadb516a71c18c5f1cb252164c2d928a10e62bfc60421135e95a7a264`), its best epoch (10) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-A-whole-vitb16-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 35.72 · +LA
  36.09 · +LA+burst 37.17 (day 40.52,
  IR 34.73) · ID test (+LA+burst) 54.87.
