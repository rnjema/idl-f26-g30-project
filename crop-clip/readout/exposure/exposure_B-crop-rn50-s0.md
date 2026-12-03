# Exposure statement — B-crop-rn50-s0

- **Readout:** OOD test (42,791 photos, 48 cameras) and ID test (8,154 photos) scored **once** on
  2026-12-03 16:12:22 UTC (crop-clip/04_eval.ipynb on Molab, run `cropclip-04-eval-B-crop-rn50-s0` id `vb6pdzfa`).
- **Configuration:** frozen in `readout_config_B-crop-rn50-s0.json` (sha256 `12967962171b5d3ea1e54d01e5fa6c95878f81e6c7e586de8d78ebf0d6615e07`), hashed in
  `readout_prereg.json` and committed (6143b6e) before any test contact. All knobs were tuned on
  OOD val (sweeps: `sweeps/B-crop-rn50-s0.csv`); the checkpoint is `cropclip-model-B-crop-rn50-s0:v0` (file sha256
  `a87b8fa15590e179553a7461b57ec16f4199578f025b2af5d34470fe77cea33d`), its best epoch (8) selected on OOD val during training.
- **Selection on test:** none. The three reported rows (raw / +LA / +LA+burst) were all frozen in
  Phase V; the headline row (+LA+burst) was chosen on val, never on test.
- **Prior test exposure:** none for this arm. Team-level exposures (October Lane-3 readouts, the
  EDA error atlas) involved different models and are disclosed in the plan's test-run log.
- **Verification:** numbers recomputed from `cropclip-testlogits-B-crop-rn50-s0:v0` against the frozen
  config — exact match with the Molab run.
- **Result (OOD test macro F1):** raw 40.75 · +LA
  42.17 · +LA+burst 43.90 (day 44.69,
  IR 46.72) · ID test (+LA+burst) 55.38.
