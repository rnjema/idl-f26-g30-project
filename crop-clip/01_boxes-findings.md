# 01 · MegaDetector boxes: findings

**Notebook:** `crop-clip/01_boxes.ipynb` · **Run:** 2026-11-29 on a Molab GPU, W&B run
`cropclip-01-megadetector-shard0of1` · **Outputs:** `crop-clip/outputs/01_c*` (the `cNN` in each
file name is the cell number) · **Artifact:** `megadetector-v5a-boxes`

## 1. The run

- **Model:** MegaDetector v5a (`md_v5a.0.0.pt`, MD5 checked) at 1280 px, keeping every box with
  confidence ≥ 0.005.
- **Speed:** 50.2 images/s, about 1.1 h for all 203,029 images. That fits easily in one Molab
  session, so we didn't split the run across machines (`SHARD = "0/1"`).
- **Result:** **550,755 box rows for 203,029 images, 0 images failed to load.** That is about 2.7
  rows per image, mostly weak boxes kept on purpose so any cutoff can be tried later without
  rerunning the detector.
- **Smoke test** (`01_c05_smoke_test_boxes.png`):
  - Boxes line up with the animals, so the coordinate convention is right.
  - Night photos work, e.g. a fox at 0.96.
  - A photo with several birds gets several boxes, and an empty photo gets none.
  - A tinamou scored only 0.11, and an agouti was missed.

## 2. The detector separates animal and empty photos well

In `01_c10_max_conf_animal_vs_empty.png`:
- Most animal photos have their best box above 0.8.
- Most empty photos have their best box below 0.05.
- The two groups overlap only between about 0.1 and 0.5.

The share of photos that get at least one box, at each cutoff (`01_c12_tau_tradeoff_table.csv`):

| Cutoff (τ) | Animal photos with a box: Train / ID val / OOD val | Empty photos with a box: Train / ID val / OOD val |
|---|---|---|
| 0.05 | 78.9 / 78.2 / 79.9 | 27.7 / 34.2 / 35.9 |
| 0.1 | 78.0 / 77.4 / 78.9 | 17.6 / 21.2 / 23.6 |
| 0.2 | 77.1 / 76.1 / 77.9 | 9.2 / 10.3 / 9.4 |
| 0.3 | 76.4 / 75.2 / 77.3 | 5.2 / 5.2 / 5.5 |
| 0.5 | 74.9 / 73.8 / 75.8 | 1.3 / 1.3 / 1.9 |

On OOD val, raising τ from 0.05 to 0.5 cuts empty photos with a box from 35.9% to 1.9%. It costs
only 4.1 points of animal photos with a box.

## 3. About 20% of animal photos have no box at any cutoff, and most of them show no animal

- **How many:** at a cutoff of 0.005, 8–11% of daytime animal photos and about 17% of infrared ones
  still have no box (`01_c11_tau_tradeoff_day_vs_ir.png`).
- **What they look like:** in `01_c16_grid_misses.png`, most of these frames are leaves, an empty
  trail, blur, or dust specks lit by the flash.
- **Why:** iWildCam labels each burst, and frames where the animal has already left keep the
  species label. This matches the 94% single-label bursts found in notebook 00.

What this means:
- **Training:** skip animal photos with no box ≥ τ_train, as the plan already says. This removes
  label noise.
- **Prediction:** calling these frames "empty" will be scored wrong, whatever τ we pick. **Burst
  averaging fixes this:** the frame takes the prediction of the other frames in its burst that do
  have a box. That makes β one of our most valuable settings, and the report has to show results
  with and without it (plan D10).

## 4. The confident "false alarms" are mostly labelling mistakes

All 8 photos in `01_c15_grid_false_alarms.png` are labelled *empty*, but they clearly show zebras,
a giraffe and a dik-dik, at confidence 0.97. These photos come from the savanna cameras.

- **Effect:** no cutoff can fix these, so they put a floor under the detector's empty rule.
- **Report:** mention it as a limit of the labels.
- **Training:** crops of empty photos with very confident boxes (conf ≥ 0.8) would teach the
  classifier "zebra = empty". Cap or drop them in 03 (notebook 02, Cell 6 counts them).

## 5. Infrared is the weak point

- Infrared animal photos are missed 7–9 points more often than daytime ones, at every cutoff.
- Empty infrared photos get fewer false boxes than daytime empties (`01_c11_tau_tradeoff_day_vs_ir.png`).
- OOD val is 63.5% infrared and OOD test only 36.7%, so the detector should do somewhat better on
  test than on val.

## 6. Boxes and crops

From `01_c13_box_count_size_category.png`, counting boxes with confidence ≥ 0.2:

- **Boxes per animal photo:** most have one, about 23% have none, and about 15% have two or more.
  The rule for photos with several boxes (top box vs average) therefore matters for a minority of
  photos.
- **Box size:** the typical box covers about 4% of the image, ranging from 0.1% to the whole
  frame. Infrared boxes are a little larger than daytime ones. Boxes as small as 0.1% of the image
  are about 60×35 px, which will look blurry after upscaling to 378 px; larger padding may help
  them.
- **Box categories:** almost no *person* or *vehicle* boxes, so we can ignore those categories.
- **Square crops with 15% padding** (`01_c17_grid_square_crops.png`) are centred on the animal.
  Black padding appears only where the box touches the image edge, as designed. The animal stays
  recognisable in day and infrared crops alike.
- **Example boxes, day vs infrared:** `01_c14_grid_animals_day_vs_ir.png`. Herds get one box per
  animal. Weak boxes (0.11) can be unreliable, e.g. one covers a whole frame blocked by vegetation.

## Decisions taken from this notebook

- **τ_det (detector cutoff):** search {0.1, 0.2, 0.3, 0.4, 0.5} on OOD val macro F1, instead of the
  plan's 0.05–0.8. The curves are flat in between.
- **τ_train (training crops):** keep 0.3. Animal photos with no box at that confidence are skipped.
- **Crop index:** keep every animal box ≥ 0.1 (notebook 02), so any τ can be tried later without
  cropping again.
- **Boxes on empty photos:** count them by confidence (notebook 02) and decide a cap in 03.
- **Burst averaging:** a priority for 04, reported separately (plan D9/D10).
- **Padding:** try 0, 0.1, 0.2 and 0.4 in notebook 02's G0 check, and cache crops at the best one.
- **Bug fixed:** Cell 17 merged the box table with the photo table, and both have a `y` column (the
  box's top edge vs the class label). It now takes only the photo columns it needs.
