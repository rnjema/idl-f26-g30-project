# Crop-CLIP: notes for the final report

Explanations, design choices and caveats collected while building and running the notebooks. Each
section gives the reasoning behind a choice, ready to adapt into the report. Numbers come from our
own runs; the source notebook or output file is named where useful. Findings per notebook are in
`00_data_eda-findings.md`, `01_boxes-findings.md` and `02_crops-findings.md`.

---

## 1. Backbones

### What "ViT-H/14 @ 378" means

- **ViT-B / L / H** are model sizes (Base, Large, Huge) of the same Vision Transformer
  architecture. They differ only in depth and width:

  | | Layers | Width | Attention heads | Image-tower parameters |
  |---|---|---|---|---|
  | ViT-B | 12 | 768 | 12 | ~86M |
  | ViT-L | 24 | 1024 | 16 | ~304M |
  | ViT-H | 32 | 1280 | 16 | ~632M |

- **"/14"** is the patch size: the image is cut into 14×14-pixel patches, and each patch becomes one
  token.
- **"@ 378"** is the input resolution: every image is resized to 378×378 px before it enters the
  model. A model is pretrained at a fixed resolution, so we feed it that size.
- **Tokens, and therefore compute,** grow with resolution and shrink with patch size:

  | Model | Tokens | Rough compute per image |
  |---|---|---|
  | ViT-B/16 @ 224 (our earlier AutoFT run) | 14×14 = 196 | 1× |
  | ViT-L/14 @ 336 (AutoFT, leaderboard #1) | 24×24 = 576 | ~10× |
  | ViT-H/14 @ 378 (our main backbone) | 27×27 = 729 | ~27× (about 2.6× ViT-L/14@336) |

- **Why resolution matters here:** many animals are small or far away. A higher resolution keeps
  more detail, at the cost of more compute.

### Which weights: DFN vs OpenAI CLIP

- **`ViT-H-14-378-quickgelu` + `dfn5b`.** `ViT-H-14-378-quickgelu` is the architecture name in
  open_clip; `quickgelu` is the activation variant, which must match how the weights were trained.
  `dfn5b` loads Apple's **DFN-5B CLIP** (`apple/DFN5B-CLIP-ViT-H-14-378`): a standard CLIP model
  (contrastive image–text training) trained on 5B image–text pairs, selected from a larger web crawl
  by Data Filtering Networks. It is one of the strongest openly available CLIP models, and it was
  the strongest model we measured (45.75 OOD-test macro F1, whole photos, fine-tuned), so it is our
  main backbone (plan D3).
- **`ViT-L-14-336` + `openai`** is OpenAI's original CLIP ViT-L/14 at 336 px, trained on 400M pairs.
  It is the backbone of AutoFT, leaderboard #1 at 52.0.

| Model | Architecture | Weights | Role in our project |
|---|---|---|---|
| OpenAI CLIP | ViT-B/16 @ 224 | OpenAI | our earlier AutoFT reimplementation (37.1); A vs B on the smallest model |
| OpenAI CLIP | ViT-L/14 @ 336 | OpenAI | AutoFT (52.0); our fair-comparison runs |
| DFN CLIP | ViT-H/14 @ 378 | Apple DFN-5B | Emmilly's whole-photo run (45.75); our main runs A and B |

## 2. Fair comparison (the expected instructor question)

**Objection:** ViT-H is bigger than the leaderboard's ViT-L and was pretrained on more data. "We beat
52.0" can't be credited to our method alone.

**How we answer it:**

1. **The main claim is controlled.** Runs A (whole photo) and B (crop) use the same backbone, the
   same recipe and the same code. The only difference is the input, so A → B isolates the effect of
   cropping. Ablation rows A–F extend this, one change per row.
2. **We repeat A vs B on AutoFT's own backbone,** OpenAI ViT-L/14@336, with the same recipe
   (`03_train_ViT-L.ipynb`). If cropping helps on both backbones, the effect isn't an artefact of
   capacity. Epoch 0 of these runs also gives zero-shot whole-photo vs crop scores for ViT-L,
   i.e. G0 for that backbone.
   We also repeat it on the smallest backbone, OpenAI ViT-B/16@224 (`03_train_ViT-B.ipynb`), the
   model of our earlier AutoFT run. Three sizes (86M, 304M, 632M parameters) show whether the gain
   from cropping shrinks or grows with capacity. A natural expectation: small models at 224 px
   gain the most, since a whole photo squashed to 224 px leaves small animals only a few pixels wide.
3. **The leaderboard number is context, not the claim.** We report our full system's OOD-test score
   next to 52.0, and say what differs: backbone, MegaDetector, and optional test-time burst metadata
   (plan D9/D10, reported with and without bursts).

## 3. The classifier head: why prompt templates

`TEMPLATES = ["a photo of {}.", "{} in the wild."]`

- **The targets are still the 182 class labels.** Training uses ordinary cross-entropy on class
  indices 0–181. The templates are used once, before training, to set the head's starting weights.
- **How the head is built:**
  1. We keep CLIP's image tower and add a linear head with 182 outputs.
  2. Each class name is filled into both templates (e.g. "a photo of tayassu pecari.", "tayassu
     pecari in the wild.") and encoded by CLIP's text tower. The two embeddings are averaged and
     normalised.
  3. These 182 vectors, times a temperature of 100, become the head's initial weights. The text
     tower is then discarded.
- **Why not a random head:**
  - **A useful starting point.** Before any training the model is already a zero-shot classifier
    (~20–24 OOD-val macro F1 in G0). A random head scores near 0, and its large early gradients
    disturb the pretrained features.
  - **Robustness under shift.** Starting from the zero-shot head is the standard recipe in WiSE-FT,
    FLYP and AutoFT, and is known to improve out-of-distribution robustness.
  - **A built-in check.** Epoch 0, before training, must reproduce the zero-shot score.
- **Why two templates:** averaging several phrasings gives a more stable class vector than one
  prompt. These two are the iWildCam prompts used by WiSE-FT, FLYP and AutoFT, so we match them.

## 4. Detect, then classify: how crops are used

- **Detector:** MegaDetector v5a (`md_v5a.0.0.pt`, MD5-checked), a YOLOv5x6 object detector trained
  on camera-trap images to find three classes: animal, person and vehicle. We used it off the
  shelf, with no fine-tuning, at its native 1280 px input, keeping every box with confidence
  ≥ 0.005 (550,755 boxes for 203,029 images, about 1.1 h on one GPU; notebook 01). Only animal
  boxes are cropped. v5a and v5b are the same architecture trained on slightly different data; we
  picked v5a.
- **Pipeline:** MegaDetector v5a (frozen) finds animal boxes. Each box is cut out as a square crop
  with 20% padding and classified by the fine-tuned CLIP model.
- **Training: one photo with 3 boxes gives 3 training examples,** each with the photo's label
  (iWildCam has one label per photo). Two consequences:
  - **Herds would dominate.** A 20-impala photo would give 20 examples, so we keep at most the 3
    most confident boxes per photo.
  - **A second species in a photo gets the wrong label.** This is rare, since 94% of bursts have a
    single label.
- **Evaluation: still one prediction per photo.** A photo with no box at or above τ_det is predicted
  *empty*. Otherwise its crops are combined, by averaging their softmax probabilities ("mean") or
  using the most confident box ("top"). The number of scored photos never changes.
- **Which training crops:**
  - **Species crops:** boxes with confidence ≥ 0.3 (τ_train, as the iWildCam Kaggle winners used).
    Animal photos without such a box are skipped (23.6% of training animal photos). Most are burst
    frames where the animal had already left (section 6).
  - **Empty crops:** boxes on empty-labelled photos with confidence 0.1–0.8, labelled *empty*. They
    teach the classifier to overrule bad boxes (leaves, rocks, shadows).
  - **Left out of training only:** the 105 boxes on empty-labelled photos with confidence ≥ 0.8.
    Notebook 01 showed these are mostly real animals (zebras, a giraffe) in mislabelled photos;
    training on them would teach "zebra = empty". **At evaluation every box at or above the cutoff
    is classified,** and no crop is ever dropped.
- **Padding 0.2 rather than G0's best (0):**
  - Zero-shot padding scores were within noise (0: 23.71, 0.2: 23.35, 0.4: 23.13, 0.1: 22.74).
  - 0.2 leaves room for random-crop augmentation without cutting off the animal.
  - Cutting the centre of a 0.2 crop (about 71% of the side) approximately recovers padding 0, so
    one cache supports both.

## 5. Preprocessing

- **Squash, don't crop.** DFN's own preprocessing resizes the whole 16:9 photo to 378×378. Nothing at
  the image edges is lost, but animals look horizontally squashed in whole-photo inputs. Crops are
  square, so they are unaffected. We use the same squash for both backbones and both modes.
- **Augmentation:** random resized crop (scale 0.9–1) and horizontal flip, the open_clip defaults.
  RandAugment is off.
- **Logit scale:** the loaded DFN model reports a logit scale of 14.3, CLIP's initial value. It
  doesn't change any argmax prediction, only how soft the zero-shot probabilities are. Our trained
  head uses a temperature of 100.

## 6. Data caveats and protocol (Limitations / Discussion)

- **OOD val is a poor stand-in for OOD test,** and every setting is tuned on OOD val.
  - OOD val: 64% infrared, 16% empty, 0.99 boxes per photo.
  - OOD test: 37% infrared, 33% empty, 1.84 boxes per photo.

  Settings that help infrared, or that depend on the empty rate or the multi-box rule, may transfer
  imperfectly. We don't retune on test (plan D7). After tuning, we compare the predicted-empty rate
  with the true rate on val.
- **Burst labels.** iWildCam labels each burst, so frames after the animal left keep the species
  label. About 20% of animal photos get no box at any cutoff, and most of them show no animal. They
  are unavoidable errors for any per-frame method, which is why burst averaging helps so much. We
  report results with and without it.
- **Labelling mistakes put a floor under the empty rule.** Some empty-labelled photos clearly show
  animals, detected at confidence 0.97. No cutoff can fix these.
- **Infrared is the weak point.**
  - MegaDetector misses 7–9 points more infrared animals than daytime ones.
  - Zero-shot crops gain +8.1 macro F1 by day but only +2.7 at night.
  - In training data, infrared goes with animals (68% of animal photos vs 17% of empty photos), a
    possible shortcut.
- **Camera text in crops.** Crops of large boxes include the camera's timestamp bar and logo, which
  identify the camera. We have an optional blanking switch (`BLANK_BARS`).
- **Disclosures** (plan D9): MegaDetector's training data is not public, and burst averaging uses
  test-time sequence metadata.
- **Protocol:**
  - Official WILDS v2.0 splits; camera-disjoint splits checked by asserts.
  - Every setting chosen on OOD val; OOD test scored once per final configuration.
  - No OOD-test photo is ever displayed.
