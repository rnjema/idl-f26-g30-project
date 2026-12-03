# Exposure statement — A-whole-vitl14-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:17:29 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-A-whole-vitl14-s0` id `tm7cbqnt`).
- **Configuration:** frozen in `readout_config_A-whole-vitl14-s0.json` (sha256 `d4fcc2f621a751b12fb83a18d3e6de703df9b1b84a75bd1c708ce58416eda2bb`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/A-whole-vitl14-s0.csv`); the checkpoint is `cropclip-model-A-whole-vitl14-s0:v0` (file sha256
  `c7f610084fec695a93000967c8267ce18a33cc9347ac23d3e6a57932374c4687`), its best epoch (9) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-A-whole-vitl14-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 48.68 · +LA
  46.66 · +LA+burst 50.77 (day 55.37,
  IR 46.94) · ID test (+LA+burst) 63.06.
