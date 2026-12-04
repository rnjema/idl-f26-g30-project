# 03 · Fine-tuning: whole photo (run A) vs crops (run B) on three backbones: findings

**Notebooks:** `crop-clip/03_train_ViT-H.ipynb`, `03_train_ViT-L.ipynb`, `03_train_ViT-B.ipynb`
(one notebook, three backbone copies) · **Runs:** late Nov – early Dec 2026 on Molab GPUs, split
across teammates; W&B runs `cropclip-03-train-<tag>`, tag = `<A|B>-<whole|crop>-<vith14|vitl14|vitb16>-s0`
· **Outputs:** `crop-clip/outputs/03_c*` (the `cNN` in each file name is the cell number) ·
**Artifacts:** `cropclip-model-<tag>` (best epoch, bf16 `best_model.pt` + `best.json`),
`cropclip-vallogits-<tag>` (`metrics.csv`, `eval_items.csv.gz`, best-epoch logits)

This notebook trains the six models. It picks each run's best epoch on OOD val, using one fixed
evaluation rule. Notebook 04 then tunes the post-hoc settings and scores OOD test once
(`04_eval-findings.md`). No test numbers are computed here (`EXPORT_TEST_LOGITS = False`).

## 1. The recipe (identical for all six runs)

| | |
|---|---|
| Model | CLIP image tower, fully fine-tuned, plus a 182-way linear head initialised from the text embeddings of 2 prompts × 182 class names, scaled by 100 (`report-notes.md` section 3) |
| Optimiser | AdamW, lr 1e-5, weight decay 0.1, 500 warmup steps then cosine, gradient clip 1.0, bf16 autocast |
| Schedule | 10 epochs, batch 64, label smoothing 0; epoch 0 = zero-shot evaluation before training |
| Augmentation | squash to the model's input size, random resized crop (scale 0.9–1), horizontal flip |
| Selection | best **OOD-val macro F1** epoch (plan D7) |
| Seed | 0 (one run per configuration) |

| | Run A (whole) | Run B (crop) |
|---|---|---|
| Training data | all 129,809 training photos | cached crops (padding 0.2): species boxes ≥ 0.3, at most 3 per photo; boxes on empty photos with confidence < 0.8, labelled *empty* |
| Evaluation per epoch | photo logits, argmax | photos with no box ≥ 0.3 → *empty*; else softmax mean over the photo's crops |

| Backbone | open_clip model | Weights | Input |
|---|---|---|---|
| ViT-H/14 (main) | `ViT-H-14-378-quickgelu` | `dfn5b` (Apple DFN-5B) | 378 px |
| ViT-L/14 (AutoFT's backbone) | `ViT-L-14-336` | `openai` | 336 px |
| ViT-B/16 (smallest) | `ViT-B-16` | `openai` | 224 px |

The smoke test (30 steps, 512 eval photos) ran first on ViT-H:
`03_c08_smoke_vith_train_inputs.png` shows the training inputs and `03_c12_smoke_vith_curves.png`
the curves.

## 2. Results: best epoch per run (OOD val, evaluation rule above)

| Backbone | Run A whole: best epoch | OOD val | Run B crop: best epoch | OOD val | Crop − whole |
|---|---|---|---|---|---|
| ViT-H/14 | 3 | 49.01 | 8 | 62.75 | **+13.7** |
| ViT-L/14 | 9 | 51.40 | 6 | 60.91 | **+9.5** |
| ViT-B/16 | 10 | 41.92 | 10 | 55.79 | **+13.9** |

Source: `04_c06_logit_check.csv`. Notebook 04 recomputed each value from the downloaded logits and
matched it to 0.01.

- **Crops win by +9.5 to +13.9 on every backbone.** On OOD test, scored in 04, the gain is +9.4 to
  +16.9.
- **On whole photos, OpenAI ViT-L beats DFN ViT-H** (51.40 vs 49.01 val; 48.68 vs 46.62 test). This
  is despite ViT-H being bigger and pretrained on more data. Our ViT-H whole run is consistent with
  Emmilly's earlier DFN run (45.75 OOD test). **On crops the order flips**: ViT-H 62.75 vs ViT-L
  60.91 on val.
- **ViT-B peaked at the last epoch in both modes**, so it is probably undertrained at 10 epochs. More
  epochs might help it. ViT-L whole also peaked late (epoch 9).

## 3. ViT-H training curves

Per-epoch tables: `03_c12_vith_whole_metrics.txt` (run A), `03_c12_vith_crop_metrics.txt` (run B).
Run A curves: `03_c12_vith_whole_curves.png`.

| Epoch | A loss | A OOD val | A ID val | B loss | B OOD val | B ID val |
|---|---|---|---|---|---|---|
| 0 (zero-shot) | — | 20.25 | 18.86 | — | 22.19 | 21.33 |
| 1 | 0.68 | 46.99 | 56.67 | 0.58 | 53.46 | 57.46 |
| 2 | 0.24 | 45.51 | 53.94 | 0.17 | 57.53 | 59.76 |
| 3 | 0.15 | **49.01** | 54.33 | 0.09 | 61.54 | 61.51 |
| 4 | 0.10 | 48.30 | 55.91 | 0.06 | 60.18 | 61.50 |
| 5 | 0.07 | 47.42 | 55.78 | 0.04 | 60.52 | 62.20 |
| 6 | 0.05 | 48.39 | 57.88 | 0.03 | 62.05 | 64.90 |
| 7 | 0.04 | 48.71 | 56.32 | 0.02 | 62.20 | 66.83 |
| 8 | 0.03 | 48.00 | 57.05 | 0.02 | **62.75** | 65.28 |
| 9 | 0.02 | 47.98 | 59.35 | 0.02 | 62.53 | 64.27 |
| 10 | 0.02 | 48.66 | 59.41 | 0.01 | 62.30 | 64.41 |

- **Most of the gain comes in epoch 1.** Whole photos go from 20 to 47, crops from 22 to 53. One
  epoch of crop training already beats the whole-photo model's best epoch.
- **The whole-photo model stops improving on OOD after epoch 3** and wanders between 45.5 and 49.0.
  Meanwhile ID val keeps rising (54 → 59) and training loss falls to 0.02. It keeps learning the
  training cameras without transferring to new ones. Its best epoch (3) partly reflects this noise.
- **The crop model keeps improving to epoch 8** and stays within 62.2–62.75 for epochs 6–10. It is
  steadier, because crops remove most of the camera background a model could memorise.
- **Training loss reaches ≈ 0.01–0.02 in both modes:** both models fit the training set almost
  perfectly. Regularisation (e.g. WiSE-FT weight averaging, as AutoFT uses) is an obvious next
  step that we did not try.
- **Zero-shot (epoch 0):** crops 22.19 vs whole 20.25. This matches notebook 02's G0 on the same
  backbone (≈ 23 at padding 0.2), and G0's small zero-shot gain (+2) grows to +13.7 after
  fine-tuning.

### Day vs infrared (ViT-H, best epochs, OOD val)

| | Day | Infrared |
|---|---|---|
| A whole (epoch 3) | 60.94 | 44.14 |
| B crop (epoch 8) | 73.02 | 56.89 |
| Gain | +12.1 | **+12.8** |

After fine-tuning, crops help infrared as much as daytime. Zero-shot G0 suggested they would barely
help at night (+2.7 vs +8.1). Infrared is still 16 points below day in both modes.

### Predicted empty

- **Run B predicts *empty* for 35% of OOD-val photos at every epoch, including zero-shot.** The true
  rate is 16%. The detector cutoff (no box ≥ 0.3 → *empty*) makes this decision, not the
  classifier. 04 analyses this (`04_eval-findings.md` section 6).
- **Run A goes from 4.8% empty zero-shot to 16–18% after fine-tuning.** That is close to the true
  rate.

## 4. Cost

| ViT-H | Train time per epoch | Eval per epoch | 10 epochs |
|---|---|---|---|
| A whole | ≈ 2,875 s (48 min) | ≈ 134 s | ≈ 8.4 h |
| B crop | ≈ 2,012 s (34 min) | ≈ 120 s | ≈ 5.9 h |

**Crop training is about 30% faster.** It has fewer training items than the 129,809 whole photos,
and decoding small cached crops is cheaper than decoding full photos. The detector itself is a
one-off cost of about 1.1 h on one GPU for all 203k images (notebook 01).

## 5. Issues met

- **Artifact versions (A-whole-vitl14-s0):** a teammate's modified copy uploaded
  `cropclip-vallogits-A-whole-vitl14-s0` more than 1,000 times with no `latest` alias. Notebook 04
  falls back to the newest committed version (v1221, best epoch 9), whose numbers matched the run's
  `metrics.csv`. The extra versions could be deleted after the report.
- **QuickGELU (ViT-L, ViT-B):** `ViT-L-14-336` and `ViT-B-16` with `pretrained="openai"` use
  standard GELU, but the OpenAI weights were trained with QuickGELU (open_clip warns). Training and
  evaluation use the same model, so the results are consistent. The L/B runs probably start slightly
  handicapped, and their zero-shot scores are slightly below what correctly configured OpenAI models
  would give. ViT-H uses the `-quickgelu` config and is unaffected.
- **Per-epoch curves for ViT-L and ViT-B** are in W&B (`metrics.csv` in each
  `cropclip-vallogits-<tag>` artifact). Only their best epochs are summarised here.

## 6. Limitations

- **One seed per run.** Epoch-to-epoch swings on OOD val are 1–3.5 points for whole photos and under
  1 point for crops (late epochs), so small differences between runs are not meaningful. The crop
  gain (+9.5 to +13.9) is far larger than this noise.
- **Epoch selection on OOD val** slightly inflates the val numbers reported here. OOD test (04) is
  untouched by this choice.
- **The evaluation rule during training is fixed** (τ 0.3, mean). Notebook 04 retunes it on val, and
  the retuned rows change val F1 by < 1 point.
- **The recipe was not tuned per backbone** (same lr, epochs and batch for all). This is deliberate,
  for a controlled comparison, but it may under-serve ViT-B, which was still improving at epoch 10.
