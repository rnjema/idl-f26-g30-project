# Exposure statement — A-whole-vith14-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:27:56 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-A-whole-vith14-s0` id `6sigrego`).
- **Configuration:** frozen in `readout_config_A-whole-vith14-s0.json` (sha256 `9d4cecce180ec54eb6cb3049e78bdb8e3b579f0ff24e47daf4d8024bbda951da`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/A-whole-vith14-s0.csv`); the checkpoint is `cropclip-model-A-whole-vith14-s0:v0` (file sha256
  `1cea1d0e339e9bb3ef2a5ba23a8b4de2a2e57476020bea706f83cc8debf80b9c`), its best epoch (3) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-A-whole-vith14-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 46.62 · +LA
  46.62 · +LA+burst 47.55 (day 55.79,
  IR 42.77) · ID test (+LA+burst) 57.26.
