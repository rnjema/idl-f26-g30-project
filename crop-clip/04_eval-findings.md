# 04 · Evaluation: ablation rows A–F, tuned on OOD val, scored once on OOD test: findings

**Notebook:** `crop-clip/04_eval.ipynb` · **Run:** 2026-12-03/04 on a Molab GPU, W&B run
`cropclip-04-eval-s0`, code at commit `025dd9d` (team repo `main`) · **Outputs:** `crop-clip/outputs/04_c*` (the `cNN` in each file name is the
cell number) · **Artifacts:** `cropclip-eval-configs` (frozen settings, logged before test was
touched), `cropclip-testlogits-<tag>` (one per run), `cropclip-eval-test` (test table)

Everything here is post-hoc on the six fine-tuned models from notebook 03 (whole and crop ×
ViT-H/14@378 DFN, ViT-L/14@336 OpenAI, ViT-B/16@224 OpenAI, seed 0). No model is retrained. Each
setting was chosen on OOD val, frozen to `frozen_configs.json`, then OOD test was scored once.

## 1. Sanity checks

- **Downloaded val logits reproduce notebook 03** to 0.01 macro F1 for all six runs
  (`04_c06_logit_check.csv`).
- **Reloaded models reproduce their saved val logits:** 99.6–100% identical predictions on 256 val
  items per run; max logit difference 0.4–1.4, from bf16 storage (`04_c13_reload_check_test_logits.txt`).
- **Test item counts:** 50,945 whole photos (OOD test 42,791 + ID test 8,154) and 86,538 crops.
- **Artifact versions:** run `A-whole-vitl14-s0` uploaded >1,000 versions of its val logits with no
  `latest` alias; 04 used the newest committed version (v1221, best epoch 9), and the check above
  passed for it. Versions used are recorded in `frozen_configs.json`.

## 2. The rows

| Row | What | Tuned on OOD val |
|---|---|---|
| A | whole photo | — |
| A + LA | + logit adjustment | τ_LA ∈ 0–2 |
| A + LA + bursts | + burst averaging | β ∈ 0–1 |
| B | crops, every box ≥ 0.1, mean of crop probabilities, no box → empty | — |
| C | B + detector cutoff and multi-box rule | τ_det ∈ 0.1–0.8, mean / top |
| D | C + whole-photo model: blend weight w, fallback for no-box photos (empty / whole) | w, fallback, τ_det |
| E | D + logit adjustment | τ_LA |
| F | E + burst averaging | β |

Rows with bursts use test-time sequence metadata and are reported separately (plan D9/D10).

## 3. Results: OOD val (tuning) and OOD test (scored once)

Macro F1 (`04_c08_val_ablation.txt`, `04_c14_test_ablation.txt`):

| Row | H val | H test | L val | L test | B val | B test |
|---|---|---|---|---|---|---|
| A | 49.01 | 46.62 | 51.40 | 48.68 | 41.92 | 35.72 |
| A + LA | 49.01 | 46.62 | 51.53 | 48.65 | 42.68 | 36.11 |
| A + LA + bursts | 51.74 | 47.55 | 55.36 | 52.70 | 44.50 | 37.20 |
| B | 62.67 | 57.01 | 61.19 | 57.10 | 55.91 | 52.32 |
| C | 62.95 | 57.36 | 61.21 | **58.12** | 56.44 | 52.58 |
| D | 63.24 | 57.85 | 61.85 | 57.91 | 56.78 | 52.61 |
| E | 63.41 | **59.27** | 61.85 | 57.91 | 56.78 | 52.61 |
| F | 65.00 | **61.54** | 63.30 | 59.12 | 57.71 | 53.70 |

Leaderboard #1 (AutoFT, OpenAI ViT-L/14@336 + WiSE-FT): 52.0.

**Our numbers to report:**

- **Best system without bursts:** ViT-H crop row E, **59.27** OOD-test macro F1 (+7.3 over 52.0).
  E is the best non-burst row on OOD val (63.41), so it was picked without looking at test.
- **Best system with bursts:** ViT-H crop row F, **61.54** (+9.5 over 52.0).
- **On AutoFT's own backbone** (OpenAI ViT-L/14@336): whole photo 48.68, crops 57.1–58.1 without
  bursts. Same backbone, same recipe, +9.4 from cropping alone.
- **Smallest model:** ViT-B/16@224 crops with no tuning at all (row B) score 52.32, already above
  the leaderboard's ViT-L/14@336 at 52.0.

## 4. The crop effect (same backbone, same post-hoc steps)

| Backbone | Level | Whole | Crop | Gain (val) | Gain (test) |
|---|---|---|---|---|---|
| ViT-H | no post-hoc (A vs C) | 46.62 | 57.36 | +13.9 | **+10.7** |
| ViT-H | + logit adjustment (A+LA vs E) | 46.62 | 59.27 | +14.4 | **+12.7** |
| ViT-H | + bursts (A+LA+bursts vs F) | 47.55 | 61.54 | +13.3 | **+14.0** |
| ViT-L | no post-hoc | 48.68 | 58.12 | +9.8 | **+9.4** |
| ViT-L | + logit adjustment | 48.65 | 57.91 | +10.3 | **+9.3** |
| ViT-L | + bursts | 52.70 | 59.12 | +7.9 | **+6.4** |
| ViT-B | no post-hoc | 35.72 | 52.58 | +14.5 | **+16.9** |
| ViT-B | + logit adjustment | 36.11 | 52.61 | +14.1 | **+16.5** |
| ViT-B | + bursts | 37.20 | 53.70 | +13.2 | **+16.5** |

(Whole/Crop columns are test.)

- **Cropping is the whole story.** It adds +6 to +17 macro F1 on test on every backbone and at
  every post-hoc level. Everything else (rows C–E) adds 0.3–2.3.
- **The smallest model gains the most** (+16.5–16.9 on test). At 224 px a squashed whole photo
  leaves small animals a few pixels wide; a crop gives them the full input. ViT-B crops (52.6) beat
  every whole-photo model, including ViT-H (46.6) and ViT-L (48.7).
- **Crops narrow the gap between model sizes.** Whole photos span 35.7–48.7 across B/L/H; crops
  span 52.6–59.3.
- **Bursts and crops overlap for ViT-L:** bursts add +4.0 to whole-photo ViT-L but only +1.2 to its
  crops, so the crop gain shrinks at that level (+6.4). For ViT-H and ViT-B they add on top.
- **Where the crop gain comes from** (Cell 9, panel D at w = 1, which keeps the detector's
  empty decision but classifies boxed photos with the whole-photo model): this scores only ≈ 1 point
  above row A on val (H 50.3 vs 49.0, L 52.2 vs 51.4, B 43.0 vs 41.9). So the detector's
  animal-vs-empty decision is worth ≈ 1 point; nearly all of the gain is from **classifying the
  cropped animal instead of the whole photo**.

## 5. Post-hoc settings (Cell 9: `04_c09_val_sensitivity.png`)

Chosen on val (`04_c08_val_ablation.txt`):

| Backbone | τ_det | rule | w | fallback | τ_LA (crop) | β (crop) | τ_LA (whole) | β (whole) |
|---|---|---|---|---|---|---|---|---|
| ViT-H | 0.2 | mean | 0.1 | empty | 0.25 | 0.7 | 0 | 0.7 |
| ViT-L | 0.1 | top | 0.3 | empty | 0 | 0.6 | 0.5 | 0.7 |
| ViT-B | 0.1 | top | 0.2 | empty | 0 | 0.4 | 0.25 | 0.6 |

- **Detector cutoff (C):** F1 is flat from τ 0.1 to ≈ 0.5, then falls; mean vs top differ by
  < 0.6. Low cutoffs are right and the choice is not fragile. On test, C adds +0.3 to +1.0.
- **Whole-photo blend (D):** a small weight (w 0.1–0.3) adds +0.3–0.6 on val; above w ≈ 0.5 F1
  drops fast. On test D is −0.2 to +0.5: within noise.
- **Whole-photo fallback for no-box photos: rejected on val for all three backbones,** by
  1.5–2.5 points at every w. Photos without a detected animal are mostly burst frames where the
  animal already left (labelled with the species) or tiny/occluded animals; the whole-photo model's
  species guesses on them are mostly wrong, and each wrong guess costs precision in a rare class,
  which macro F1 weights as much as a common one. Calling them *empty* only costs the one *empty*
  class.
- **Logit adjustment (E):** best τ_LA is 0–0.25 for crops and 0–0.5 for whole photos; above 0.5 F1
  drops steeply. The fine-tuned models are already balanced across classes. ViT-H's 0.25 added
  +0.2 on val but +1.4 on test.
- **Burst averaging (F):** F1 rises slowly up to β 0.6–0.7, then **drops 6–8 points at β ≥ 0.8**.
  The chosen β sits just below that cliff, a risk for transfer, but on test it held: +2.3 (H),
  +1.2 (L), +1.1 (B).

## 6. Empty decisions (Cell 10: `04_c10_empty_camera_class.txt`)

| | True empty | Whole rows predict empty | Crop rows predict empty |
|---|---|---|---|
| OOD val | 16.0% | 15.7–16.5% | 33.7–35.1% |
| OOD test | 33.0% | 32.1–33.2% | 43.7–44.7% |

- On val, crop rows call **21–22% of animal photos empty** (whole rows: 1%), while catching 99–99.7%
  of truly empty photos (whole rows: 94–95%). *Empty* F1 for ViT-H falls from 94.7 to 63.1.
- These are animal photos with no animal box at τ_det. Notebook 01/02 found ≈ 20–23% of animal
  photos have no box at any useful cutoff, mostly burst frames where the animal had left. They are
  errors for any per-frame method.
- **Animal boxes only:** person/vehicle boxes are not cropped, so the `motorcycle` class (220 OOD-val
  photos) is always predicted empty (F1 14.1 → 0). At most ≈ 0.2 macro F1; a known gap.

## 7. Per camera and per class (ViT-H, OOD val, A + LA vs E)

- **Cameras:** the largest gains are on cameras with small or distant animals: camera 27 (+19.0
  accuracy), 320 (+18.9), 108 (+12.9), 309 (+8.4). The largest losses are small: camera 81 (−5.1),
  66 (−4.2), 175 (−3.1); these are mostly infrared cameras.
- **Classes gained** (rare, small animals): *Hystrix cristata* +85.7, *Geotrygon montana* +64.7,
  *Peromyscus* sp. +59.6, *Panthera pardus* +53.8, *Dasypus novemcinctus* +50.7, *Claravis pretiosa*
  +50.0, *Mazama pandora* +40.8, *Pan troglodytes* +40.2.
- **Classes lost:** *Genetta tigrina* −48.2 (42 photos; probably detector misses at one camera),
  *empty* −31.6 (section 6), *motorcycle* −14.1 (animal boxes only).

## 8. Day vs infrared on OOD test

| ViT-H | Day | Infrared |
|---|---|---|
| A (whole) | 54.13 | 40.51 |
| E (crops) | 64.77 | 53.44 |
| Gain | +10.6 | **+12.9** |

Zero-shot G0 (notebook 02) found crops helped much less at night (+2.7 vs +8.1). After fine-tuning,
crops help infrared photos at least as much as daytime ones. Infrared remains ≈ 11 points below day.

## 9. Val → test transfer

- Test is lower than val for every row: −2.4 to −7.3 for whole rows (ViT-B drops most), −3.1 to
  −5.7 for crop rows.
  OOD val and test differ (val 64% infrared / 16% empty / 0.99 boxes per photo; test 37% / 33% /
  1.84). The ranking of whole vs crop never flips.
- Among crop rows, val and test disagree on the small steps: on test ViT-L row C (58.12) beats its
  tuned rows D/E (57.91), and ViT-H gained more from logit adjustment on test (+1.4) than val (+0.2).
  These steps are within noise; we report the frozen val choices, not the best test row.
- ID test agrees: crops improve ID-test macro F1 too (ViT-H 56.0 → 64.9, ViT-L 58.4 → 65.1,
  ViT-B 53.0 → 59.9).

## 10. Limitations to state

- **One seed** per run. WILDS leaderboard entries average 3 seeds; differences of < 1 point between
  post-hoc rows are not meaningful.
- **QuickGELU mismatch on ViT-L and ViT-B:** both 03 and 04 build `ViT-L-14-336` / `ViT-B-16` with
  `pretrained="openai"`, whose weights were trained with QuickGELU, while the config uses standard
  GELU (open_clip warns). Training and evaluation match, so the results are consistent, but the L/B
  runs probably start slightly handicapped. ViT-H uses the `-quickgelu` config and is unaffected.
- **Not a like-for-like leaderboard entry:** extra frozen component (MegaDetector, whose training
  data is not public), bigger backbone for the headline (ViT-H DFN), single seed, and bursts use
  test-time metadata. The controlled claims are A vs B within each backbone.
- **Detector recall bounds the crop pipeline:** ≈ 22% of animal photos are predicted empty.
