# 00 · Data and EDA: findings

**Notebook:** `crop-clip/00_data_eda.ipynb` · **Run:** 2026-11-29 on Molab, W&B run `cropclip-00-eda`
(id `2zua01ff`), commit `82297bc` · **Outputs:** `crop-clip/outputs/00_c*` (the `cNN` in each file
name is the cell number) · **Artifact:** `iwildcam-image-stats`

## 1. The dataset checks pass

- The archive (team HF mirror, pinned revision) matched its SHA-256, and `metadata.csv` matched its
  MD5. **203,029 images and 182 classes**, with the official split sizes.
- **Cameras are disjoint between Train (243), OOD val (32) and OOD test (48).** ID val and ID test
  use training cameras only. All of this is enforced by asserts in `common.verify_protocol`.
- Every image is readable.

| Split | Photos | Cameras | Bursts | Classes | % empty | % infrared |
|---|---|---|---|---|---|---|
| Train | 129,809 | 243 | 24,109 | 182 | 37.0 | 49.2 |
| ID val | 7,314 | 146 | 1,352 | 71 | 40.4 | 44.7 |
| OOD val | 14,961 | 32 | 2,533 | 75 | 16.0 | 63.5 |
| ID test | 8,154 | 164 | 1,474 | 87 | 24.6 | 53.8 |
| OOD test | 42,791 | 48 | 7,016 | 102 | 33.0 | 36.7 |

Source: `00_c07_split_overview.csv`.

## 2. OOD val is a poor stand-in for OOD test

The two OOD splits differ a lot, and we tune every setting on OOD val. Per split:

- **OOD val:** 64% infrared, 16% empty, 75 classes.
- **OOD test:** 37% infrared, 33% empty, 102 classes. Its photos peak at 10:00–12:00, so it is
  mostly daytime (`00_c11_ir_hour_brightness.png`).

What this means for us:
- **Detector cutoff:** a τ_det tuned on val will see twice as many empty photos at test time. After
  tuning, compare the predicted-empty rate with the true rate (plan section 7), and say so in the
  report.
- **Infrared:** settings that help infrared photos count for more on val than on test.

## 3. Infrared goes with animals, so the model could use it as a shortcut

The infrared flag is a colourfulness threshold of 3.0. Its histogram shows a clean spike at 0–1 for
infrared photos, then a thin flat band of dull daytime photos
(`00_c06_ir_threshold.png`).

| Split | % infrared (animal photos) | % infrared (empty photos) |
|---|---|---|
| Train | 68.3 | 16.6 |
| OOD val | 72.2 | 18.3 |
| OOD test | 48.5 | 12.7 |

Source: `00_c12_ir_share_animal_vs_empty.csv`.

Most empty photos are daytime frames, probably triggered by vegetation moving in the sun. A model
can learn "infrared means animal". This matters most on OOD test, where animal photos are much less
often infrared (48.5%).

## 4. The class distribution is very long-tailed

Macro F1 weights every class equally.

- Training images per class range from about 1 to 10,000+ (`00_c08_class_long_tail.png`).
- **OOD test scores 102 classes.** 13 of them have only 1–9 training images, and 32 more have only
  10–99 (`00_c10_train_images_per_eval_class.csv`).
- Each split's top classes differ (`00_c09_top20_classes_per_split.png`).

Classes with few training images will decide macro F1. That is the case for logit adjustment
(τ_LA, plan row E).

## 5. Few training cameras is the strongest warning sign

- **13 OOD-test species were seen at ≤ 2 training cameras.** These are the red points in
  `00_c15_train_cameras_per_test_species.png`. The previous EDA scored them at F1 ≈ 0 on new
  cameras.
- Species with more training images tend to appear at more cameras, but the spread is wide.
- `00_c22_grid_few_camera_species.png` shows the single background the model sees for some of
  these species.

Cropping the animal is our main tool against learning the background.

## 6. Cameras vary a lot

- **Photos per camera:** a few cameras produce most of the photos in every split
  (`00_c13_photos_per_camera.png`).
- **Species per camera:** most cameras see 1–12 species (`00_c14_species_and_empty_rate_per_camera.png`).
- **Empty rate per camera:** two groups. Many cameras have almost no empty photos, and a second
  group is 80–100% empty.

A per-camera error breakdown (plan section 7) will therefore be uneven.

## 7. Bursts carry almost one label each

| Split | Bursts | Mean frames | Single-label share |
|---|---|---|---|
| Train | 24,109 | 5.4 | 0.937 |
| OOD val | 2,533 | 5.9 | 0.936 |
| OOD test | 7,016 | 6.1 | 0.933 |

Source: `00_c16_burst_stats.txt`, `00_c16_burst_length.png`.

About 94% of bursts have a single label, which makes burst averaging (β, plan row F) a strong
post-hoc step. The flip side: frames get the burst's label even when the animal has left the
frame. Notebook 01 confirms that these frames exist.

## 8. Preview grids

The grids show only train, ID val and OOD val photos; no test photos were viewed.

| File | Shows |
|---|---|
| `00_c18_grid_random.png` | random photos |
| `00_c19_grid_day_vs_ir.png` | day vs infrared |
| `00_c20_grid_common_species.png` | common species |
| `00_c21_grid_empty_day_vs_ir.png` | empty photos, day vs infrared |
| `00_c22_grid_few_camera_species.png` | species seen at 1–2 training cameras |

Animals are often small, dark, blurred, or only partly in the frame, especially at night. That
supports detecting the animal first and cropping it.

## Decisions taken from this notebook

- **Infrared rule:** keep colourfulness ≤ 3.0 as the infrared flag. Report every metric for day vs
  infrared separately.
- **Val/test mismatch:** don't retune on test. Report the predicted-empty rate against the true
  rate on val.
- **Plan steps confirmed:** logit adjustment (row E) and burst averaging (row F, reported with and
  without) stay in the plan.
