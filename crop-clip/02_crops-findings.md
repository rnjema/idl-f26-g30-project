# 02 · Crop index and G0 go/no-go: findings

**Notebook:** `crop-clip/02_crops.ipynb` · **Run:** 2026-11-29 on a Molab GPU, W&B run
`cropclip-02-crops`, commit `82297bc` · **Outputs:** `crop-clip/outputs/02_c*` (the `cNN` in each
file name is the cell number) · **Artifacts:** `crop-index`, `g0-zeroshot-val` · **Local cache:**
`/marimo/data/cropclip/crops/pad20_px378/`

## 1. The crop index

Every MegaDetector animal box with confidence ≥ 0.1 becomes one crop. A crop gets its photo's
label. One photo with 3 boxes gives 3 training crops. At evaluation, the crops are combined back
into one prediction per photo.

**218,626 crops from 203,029 photos** (`02_c07_crop_index_info.txt`):

| Split | Photos | Crops ≥ 0.1 | Crops ≥ 0.3 | Crops ≥ 0.5 |
|---|---|---|---|---|
| Train | 129,809 | 111,934 | 95,673 | 86,775 |
| ID val | 7,314 | 5,405 | 4,510 | 4,156 |
| OOD val | 14,961 | 14,749 | 13,431 | 12,733 |
| ID test | 8,154 | 7,816 | 6,922 | 6,436 |
| OOD test | 42,791 | 78,722 | 66,151 | 56,180 |

Source: `02_c06_crop_counts_per_split.txt`.

**OOD test has 1.84 boxes per photo, while OOD val has 0.99.** Test has many more herd photos,
probably the savanna cameras. So the rule for photos with several boxes will matter more on test
than val shows. Counting test boxes uses no labels and shows no test photos, so it stays within
the protocol.

## 2. What the training rule keeps

The rule (plan section 4): use species crops with confidence ≥ 0.3, skip animal photos without
such a box, and label boxes on empty photos as *empty*.

| | Train | ID val | OOD val |
|---|---|---|---|
| Animal photos | 81,788 | 4,359 | 12,562 |
| Kept (box ≥ 0.3) | 62,505 | 3,278 | 9,713 |
| Skipped (no box) | 19,283 (23.6%) | 1,081 (24.8%) | 2,849 (22.7%) |
| Species crops ≥ 0.3 | 93,135 | 4,357 | 13,299 |
| Empty photos | 48,021 | 2,955 | 2,399 |
| Empty crops, conf 0.1–0.3 | 6,948 | 512 | 472 |
| Empty crops, conf 0.3–0.5 | 1,933 | 115 | 86 |
| Empty crops, conf 0.5–0.8 | 500 | 35 | 44 |
| Empty crops, conf ≥ 0.8 | 105 | 3 | 2 |

Source: `02_c06_train_rule_counts.csv`.

- **Skipped photos:** 23.6% of training animal photos have no box ≥ 0.3, matching notebook 01.
  Most are burst frames where the animal isn't visible.
- **Herd weight:** 1.49 species crops per kept photo. That's modest, but notebook 03 should still
  cap the crops per photo or weight each crop by 1 / (crops in its photo), so herds don't dominate.
- **Empty crops:** 9,486 in train, about 9% of training crops, while 37% of photos are empty.
  That's fine, because the detector makes most empty decisions.
- **Recommendation for 03:** drop the 105 empty crops with confidence ≥ 0.8, which are mostly
  mislabelled animal photos (notebook 01, Cell 15). Keep the 0.1–0.8 ones as examples of boxes
  that aren't animals.

## 3. G0: zero-shot DFN ViT-H/14, whole photos vs crops (OOD val only) → GO

Setup: DFN ViT-H/14 @ 378 (`dfn5b`), no training, with a zero-shot head from 182 class names × 2
prompts. G0 scored about 90 versions: whole photo, whole photo with the detector's empty rule, and
crops at each padding (0, 0.1, 0.2, 0.4), each cutoff τ (0.1–0.5), and each rule for photos with
several boxes (top box or average).

| Best version per family | Macro F1 | Accuracy | Predicted empty | Day | Infrared |
|---|---|---|---|---|---|
| Whole photo | 20.14 | 23.9 | 4.7% | 27.95 | 17.70 |
| Whole photo + empty rule (τ 0.5) | 20.72 | 36.5 | 36.6% | 29.65 | 17.76 |
| **Crops** (padding 0, τ 0.5, mean) | **23.71** | 37.5 | 36.8% | **36.05** | **20.44** |

Sources: `02_c13_g0_verdict_day_vs_ir.txt`, `02_c12_g0_top15_configs.csv`, `02_c13_g0_tau_curve.png`.

- **Crops beat whole photos by +3.6 macro F1** with no training. The empty rule accounts for +0.6
  of that; cropping accounts for +3.0. The absolute numbers are low because this is zero-shot. G0
  only compares versions against each other.
- **The empty rule mainly fixes accuracy** (24% → 37%): zero-shot DFN almost never predicts empty.
  Macro F1 gains little because empty is only one of 75 classes.
- **Crops help daytime photos far more than infrared:** +8.1 points by day, +2.7 at night. Night
  crops stay small, grey and blurred, which supports the planned grayscale / low-light
  augmentation. OOD test is 63% daytime, so test may gain more from crops than val does.
- **The other settings are within noise.**
  - Padding: 0 gives 23.71, 0.2 gives 23.35, 0.4 gives 23.13, 0.1 gives 22.74. Not monotonic.
  - Cutoff τ: flat, rising slightly up to 0.5, so 04 should also try 0.6 and 0.7.
  - Mean vs top box: mean ahead by 0.3.
  - Forbidding "empty" when a box exists: changes nothing.
- **37% of OOD-val photos are predicted empty, while 16% really are.** Almost all of the gap is
  the burst frames with no visible animal. Burst averaging (plan row F) should close it.

## 4. The crop cache

- **Done:** 218,626 crops at **padding 0.2**, 378×378, JPEG quality 95, complete
  (`02_c16_crops_summary.json.txt`).
- **Why 0.2 rather than G0's best (0):**
  - The paddings are within noise.
  - 0.2 leaves room for training augmentation without cutting off the animal.
  - Cutting the centre of a 0.2 crop (about 71% of the side) roughly recovers padding 0, so 03 can
    test both from one cache.

**Preview** (`02_c15_cache_preview_pad20.png`):
- **Confident species crops look right:** impala, curassows, L'Hoest's monkey, ocellated turkey.
- **Empty crops are the hard examples we want:** a leaf, a dark blob, a dirt mound, vegetation.
- **Camera text leaks into crops of large boxes.** When a box nearly fills the frame, the crop
  includes the camera's timestamp bar, temperature and brand logo, plus black padding. That text
  identifies the camera: a background shortcut the crops were meant to remove. The whole-photo
  baseline has it too.
  - **Option for 03:** blank the top and bottom info bars (about 4–6% of the height) before
    cropping, then compare against not blanking. Check first how many crops touch those bars.
- **Weak boxes can be label noise.** A peccary crop at confidence 0.47 shows only sunlight flare.
  Raising τ_train from 0.3 to 0.5 drops 9% of training crops (95,673 → 86,775). Worth an ablation
  only if time allows; the Kaggle winners used 0.3.

## 5. Notes on the run

- **Preprocessing:** DFN's own preprocessing squashes the whole 16:9 photo to 378×378, with no
  crop. Nothing at the edges is lost, but animals look narrower. Say this when describing the
  whole-photo baseline.
- **Logit scale:** it showed 14.3, the CLIP starting value. It doesn't change argmax predictions,
  only how soft the "mean" rule's probabilities are. Run 03's heads learn their own scale.
- **Unauthenticated HF download:** the weights came down without an HF token. It works but is
  rate-limited; setting `HF_TOKEN` speeds it up.

## Decisions taken from this notebook

- **G0 = GO:** train the crop classifier (run B), alongside the whole-photo baseline (run A).
- **03 trains from the padding-0.2 cache.** Padding 0 can be tested by cutting the centre.
- **Training crops:** τ_train = 0.3; cap the crops per photo or weight by 1/n; drop empty crops
  with confidence ≥ 0.8; consider blanking the camera info bars.
- **Notebook 04:** search τ_det over 0.1–0.7, try the mean and top rules, and treat burst averaging
  as a priority. Report the multi-box rule's sensitivity, since test has twice as many boxes per
  photo.
