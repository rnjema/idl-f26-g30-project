# MegaDetector training-data disclosure — @867_f16
## Known facts
- **Detector:** MegaDetector v5a.0.0 (YOLOv5 family), weights MD5-pinned in common.py and frozen for the whole study
- **Detector label space:** animal / person / vehicle only — it carries no species information, so even a leaked location cannot leak a class label
- **Public statement on training data:** the authors describe MDv5a as trained on multiple camera-trap datasets including the WCS Camera Traps data that iWildCam derives from, with some locations held out per region for evaluation; the full training list is not public
- **Our benchmark provenance:** WILDS iWildCam v2.0 (Koh et al. 2021, arXiv:2012.07421), built from WCS Camera Traps with locations split into camera-disjoint train/val/test slabs
- **Why an automated overlap check is impossible:** metadata.csv carries integer location IDs only; no public mapping from these IDs to WCS site names exists

## Checks this notebook ran
- train/val/test cameras disjoint — asserted by cc.verify_protocol in Cell 3 ({'train': 243, 'val': 32, 'test': 48})
- detector frozen and shared across arms A and B — same pinned weights + same crop index artifact for both arms — detector training data cannot confound the controlled A/B gain
- classifier never trains on test cameras — 03_train Cell 6 asserts train-split photos only and no camera leakage into OOD val
- OOD test = 48 unseen cameras — asserted; per-arm sealed reads were one-shot under frozen config hashes (readout_config_*.json, plan D7)

## **Residual risk:** if MDv5a's training data included the locations that became our 48 OOD-test cameras, detection there is easier than at a truly new site. This cannot inflate the *controlled* claim — the detector is identical for arms A and B, so the crop-vs-whole delta is immune by construction — but absolute-number comparisons (e.g., vs the 52.0 leaderboard entry) carry the caveat 'detector in the loop, disclosed non-standard setting' that the abstract already states. If the team obtains the WCS site mapping before the Dec 9 deadline, replace this paragraph with the checked result; the table above is the template.
