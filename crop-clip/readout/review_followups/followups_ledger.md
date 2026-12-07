# Piazza @867 follow-ups — status ledger (built by 06_peer_review_followups.ipynb)

| followup | question | where | status | artifact | report_section |
|---|---|---|---|---|---|
| @867_f1 | detector recall by species × day/IR | Part 2a | done in this notebook | species_detector_recall_test.csv | Analysis § detector coverage |
| @867_f1 follow-up | realized per-species crop-vs-whole F1 | Part 2b/2c | done in this notebook | species_crop_vs_whole_{test,val}.csv + species_recall_vs_crop_gain_test.png | Analysis § per-species fairness + Limitations |
| @867_f2 | burst-label explanation of the 22% no-box figure | answered on Piazza | done (no computation owed) | — | Analysis § error attribution |
| @867_f3 | why crop-as-augmentation hurts | answered on Piazza | done (supported by the X2b falsification, CI in the ledger) | — | Extensions § negative result |
| @867_f4 | why night gains more than day | answered on Piazza | done (sealed test: IR gain larger on 3 of 4 backbones) | readout/results_table.md | Results |
| @867_f5 | error share from inaccurate crops | 05_error_attribution | done 2026-12-06 | readout/error_attribution_*.csv | Analysis § error attribution |
| @867_f6 | per-step contribution of τ/multi-box/blending/LA | 04_eval sweeps (+ report) | partially: sweeps exist; report states the bundle adds +1–2 and discloses that per-step ablation was not run | readout/sweeps/ | Ablations |
| @867_f7/f10/f12 | camera-ID probe on crop features | Part 1 | staged — needs the image dataset + GPU; auto-disabled on machines without images (flip RUN_PART1_PROBE on the GPU box) | camera_probe_crop_vs_whole.csv/.png | Analysis § mechanism |
| @867_f8 | baselines + missing related work / uncited references | report writing | pending (writing task: inline citations for all 9 refs, themed related-work section, YOLO-CLIP 10.7 row into the results table) | — | Related work / Results |
| @867_f9 | position invariance vs background cues | answered on Piazza | done (conceptual) | — | Discussion |
| @867_f11 | blanking switch for timestamp/logo bars | Part 3 (blanked-crop) | staged — run with RUN_PART3_TRAINING on the GPU box | part3_blanked-crop_history.csv | Ablations § leak effect |
| @867_f12 | camera cues in crops with timestamps/logos | Part 1 + Part 3 | answered jointly: Part 1 measures whether the fingerprint survives; Part 3's blanked-crop measures whether removing the text changes accuracy | camera_probe_crop_vs_whole.csv + part3_blanked-crop_history.csv | Analysis § mechanism |
| @867_f13/f15 | background removal vs zoom decomposition | Part 3 (masked-black) | staged — run with RUN_PART3_TRAINING on the GPU box | part3_masked-black_history.csv | Ablations § decomposition |
| @867_f14 | handling of MegaDetector failures (predict empty) | answered on Piazza | done (whole-photo fallback measured worse, −1.5–2.5) | — | Method § cascade |
| @867_f16 | MD training data vs OOD-test cameras | Part 4 | done in this notebook (checkable part + disclosure) | md_training_data_disclosure.md | Limitations / disclosure box |
