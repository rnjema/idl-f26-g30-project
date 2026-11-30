---
title: "Team Experimentation Runbook — Camera-Trap OOD Generalization"
subtitle: "How to set up, how we coordinate, and the full (compute-unconstrained) experiment program. A shared reference for Team Support Vector. Pair with the Compendium for the science."
author: "Team Support Vector (IDL F26 G30)"
date: "28 November 2026"
---

::: {.note title="How to use this runbook"}
This is the **operational** document: environment setup, who owns what, how to run and log an experiment, and the full program to work through. It is deliberately short on the *why* — that lives in the **Compendium** (`ascollab_compendium.pdf`), which has the anchoring theory, every module, the statistics and the counter-positions. When this runbook says "see the Compendium", it means read that section before you run.

**Golden rules, before anything else.** (1) The test set **T is never touched** until the final promotion run. (2) **V-dev chooses, V-cal confirms once.** (3) A threshold is **frozen before the first run** of its card and only ever changes through the append-only deviation log. (4) **Every run saves per-sample logits and a run-record.** (5) When in doubt, ask in the channel and check the shared sheet before launching — do not run a cell someone already owns.
:::

# The science in one page

**The problem.** Classifiers trained on camera-trap images fail at new camera locations. On iWildCam-WILDS the unit of generalisation is the *camera*, not the image, so everything — slabs, bootstrap, uncertainty — is counted over cameras.

**The anchoring theory (NCS).** OOD robustness is won by *subtraction* — stopping the model from using camera-identifying nuisance signals (habitat background, sensor/IR fingerprint, site label prior) — not by adding capacity. The **master falsifier** is the 194-way camera-ID linear probe: an intervention that helps OOD should *lower* camera-ID recoverability. If our best model gains OOD without the probe falling, we were lucky, not right, and we say so.

**The claims we test.**

| Claim | Plain statement |
|:---|:---|
| S1 | The loop + restoration recipe beats the free baseline (A then logit-adjustment) on unseen cameras |
| S2 | The loop matches an untied, FLOP-matched control with **fewer parameters** (efficiency) |
| S3 | A cosine-prototype head adds to the stage-1 winner |
| S4 | A contraction penalty removes extrapolation brittleness at no accuracy cost |
| S5 | Distillation from frozen teachers adds to the winner |
| S6 | The recipe holds across backbone families (ResNet, ViT, ConvNeXt) |

**The modules** (full definitions in the Compendium, §4–5): `L` weight-tied refinement loop; `R` clean-view restoration loss; `A` IR/low-light augmentation; `C`/`W` logit adjustment and seed soup (both in the baseline); `U`/`PL` the untied and placebo controls; `P`/`K` prototype head and contraction; `D` distillation; and the candidate arms `crop` (detector foreground), `bs` (band-split), `uatt` (untied-pass attention).

::: {.eli5 title="The whole project in one breath"}
Teach the model to recognise the animal, not the campsite. Prove it by showing the model got *worse* at guessing which camera took the photo while getting *better* at the species. Do it cheaply, measure the wobble before trusting any gain, and write down what would prove us wrong before we run.
:::

# Roles and ownership

Assign one owner per role. On a small team one person can hold several; the minimum viable split is three people (harness+stats, data, and one lane). Put names in the shared sheet so there is a single source of truth for who to ask.

| Role | Owns | First deliverable |
|:---|:---|:---|
| **Harness lead** | X0 build: assertions A1–A10, evaluator, camera bootstrap, run-record writer, the loop adapters | A green X0 harness and a measured `c` |
| **Data lead** | Data download + verify, slab manifest + hash, slice definitions, WP0.5 MegaDetector boxes + coverage | `slabs.json` with its hash; `boxes.parquet` with a coverage report |
| **Lane leads (×3)** | One backbone each (L1 ResNet, L2 ViT, L3 ConvNeXt): that lane's X2 / X4 / X5 / candidate-arm runs | Their lane's A/A noise number and θ_eff |
| **Stats / analysis lead** | θ_eff, the bootstrap, the camera-ID probe, applying the decision rules, the weekly readout | The decision table filled in for stage 1 |
| **Audit lead** (optional) | Pillar-4 VLM audit (abstention + disagreement), on a disjoint camera split | Judge calibration report |

::: {.caveat title="One person must own the frozen state"}
Exactly one person (the stats lead by default) owns freezing a pre-registration and recording its hash. Two people freezing different thresholds for the same card is the fastest way to invalidate a result. Freezing is a deliberate, announced act, not a side effect of starting a run.
:::

# Environment setup

Do these in order. Steps 1–4 are the same for everyone; step 5 depends on whether you run locally or on the cluster/Modal.

**1. Clone and enter the repo.**
```bash
git clone <repo-url> idl_f26_g30_project && cd idl_f26_g30_project
git checkout -b loop-recipe            # work on a branch, not main
```

**2. Python environment.** The repo pins Torch to the CUDA 12.8 index.
```bash
python -m venv .venv && source .venv/bin/activate
make requirements-train                # installs requirements-train.txt (cu128 Torch)
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**3. Paths.** Everything reads from `iwild/config.py`, overridable by environment variable. Set these once (e.g. in your shell profile) so the whole team uses the same layout:
```bash
export IWILD_DATA_DIR=/data/iwildcam        # big disk
export IWILD_MODELS_DIR=/data/models
export IWILD_REPORTS_DIR=$PWD/reports
```

**4. Data.** The labelled release is the Hugging Face mirror `pangwei/wilds-iwildcam` (a byte-for-byte copy of the WILDS CodaLab bundle, pinned to commit `472677590…`, dataset SHA-256 `05c872f46e…`). Budget ~27 GB free at peak (12 GB archive + ~15 GB extracted).
```bash
python iwild/dataset.py download           # or: modal run scripts/modal_autoft.py::download_data
python iwild/dataset.py verify             # split sizes, class count, camera leakage
```
Record the dataset SHA-256 and the WILDS commit in your run-records — that is what makes the pipeline reproducible from a fixed data state.

**5. Detector boxes (WP0.5), for the `crop` arm.** The release has **no** bounding boxes. Run MegaDetector v5 once over the extracted images and cache to parquet, then assert coverage:
```bash
python -m iwild.data.build_boxes --out $IWILD_DATA_DIR/boxes.parquet
python -m iwild.data.check_boxes  --require-coverage 1.0   # every image has a box or an empty-frame flag
```

**6. Compute backends.**
- *Local GPU:* nothing more needed; use for smoke tests and small cells.
- *Modal (cluster):* follow the pattern in `scripts/modal_autoft.py`; the GPU is chosen by `IWILD_GPU`. The loop-training entry point `scripts/modal_loop.py::cell_run` is built in WP4.
- *Weights & Biases:* `wandb login`; the project is `idl-g30-loop` (see §7 for run naming).

**7. Verify your setup is sound.**
```bash
python iwild/loop_manifest.py build && python iwild/loop_manifest.py verify   # slabs + hash, A1/A2
python scaffold/r0_checks.py                                                  # adapter wiring checks
make lint                                                                     # line length 99, must pass
```

::: {.caveat title="What was not verified from the design desk"}
Pretrained-weight loading, the `open_clip` ViT tower's equality check, GPU memory/speed, and the real per-image throughput are all unmeasured — the harness lead confirms them in X0. Whether batch 16 at 448 px fits your card is an open question; test it in the smoke run. The slab manifest has only been exercised on synthetic metadata; the data lead runs it on the real `metadata.csv` and confirms a `sequence` column exists (if not, the code falls back to camera-disjointness and that is logged).
:::

# Repo conventions

Follow these so the harness stays coherent across six people.

- **CLIs are Typer commands**, logging through **loguru**. New scripts follow the same shape.
- **Paths come from `iwild.config`** — never hard-code a path.
- **Protocol rules are assertions in code**, not a separate test suite. A1–A10 must stay green; a red assertion stops a run loudly.
- **Line length 99; `make lint` passes before every commit.**
- **Every run carries a track tag:** `nonstandard:arch` (loop/crop), `nonstandard:clip` (ViT CLIP init), `nonstandard:distill` (teacher distillation), `test-time-stats` (any test-time statistic). No lane is `standard`, so nothing here is a standard-track leaderboard entry.
- **Every run writes a run-record JSON and per-sample logits** (schema in §7). A run without its logits cannot be bootstrapped, souped or probed — so it does not count.
- **Branch, don't push to main.** One PR per work package; the harness lead reviews changes that touch assertions.

# The full program (no compute cuts)

Because we are **not compute-constrained**, we run the uncompromised version. What changes from the budget plan, and what does not:

::: {.note title="Compute-unconstrained settings"}
**Changed (spend the compute):**

- **Seeds: n = 5 for every cell**, and **n = 8 for the two stage-1 primaries** (S1, S2). More seeds shrink the *training-noise* part of the error and tighten the minimum detectable effect (at s_d = 0.5: 0.72 at n=3 → 0.56 at n=5 → 0.44 at n=8).
- **All three lanes run in full and in parallel**, each with the complete cell set (not the reduced set), one lane lead each.
- **Every conditional stage is ON:** the placebo cell always runs; X6 always runs; the K arms always run; X5 distillation runs with teachers cached up front; all candidate arms (`crop`, `bs` + its global-filter control, `uatt`) run; the Pillar-4 VLM audit runs.
- **Run the full training schedule directly** rather than a cheap proxy. X6 (proxy-vs-full) becomes a *consistency check* we still report, not a gate that holds back promotion.
- **Resolution:** ResNet at its full 448 px; ViT and ConvNeXt at 224.
- **No cut list.** Nothing is dropped for budget.

**Unchanged (compute cannot buy these):**

- The statistics: θ_eff = max(θ_declared, 2·SE_AA), the camera-cluster bootstrap (B = 10,000), V-dev selection, one V-cal confirmation, T touched once.
- The master falsifier (camera-ID probe) and the per-band probes for the candidate arms.
- The gates G0–G7 and the decision table.
:::

**Per-lane cell set (each at n = 5, primaries at n = 8).** This is one lane; replicate for L1/L2/L3.

| Stage | Cells | Purpose |
|:---|:---|:---|
| X0 | `A` ×(6 for A/A) + 3 lr trials | Harness, noise floor, learning rate |
| X2 factorial | `000, A, L, R, L+R, A+L, A+R, A+L+R, U+A, U+R+A` (+ `A+L+R+PL` placebo) | S1, S2, mechanism checks |
| X6 | `A`, `A+L+R` at full schedule | Schedule-consistency check |
| X3 | winner at T∈{2,4,8} (inference only) | Horizon / K precondition |
| X4 | `O2 (+P)`, `C1 (A+P)`, `C2 (untied+P)`, `O3 (+K)`, `O4 (+P+K)` | S3, S4 |
| X5 | `A+D`, `winner+D` (+ teacher ablation) | S5 |
| X2b candidate arms | `winner+crop`, `winner+bs` + global-filter control, `uatt` (ViT lane) | NCS channel tests |
| X8 | winner retrained on all 243 cameras | Promotion, T read once |

::: {.caveat title="More compute does not buy more cameras — the honest ceiling"}
The binding constraint is **16 development cameras**, and no amount of compute changes that. Extra seeds narrow training noise but **not** the camera-cluster bootstrap interval, which is set by how many cameras we have. So gate **G2 can still fail**: if the effect is below what 16 cameras can resolve, we record "below resolution" and stop — that is a result, not a failure. Running all three lanes also widens the multiple-comparison surface; we keep **one primary per claim per lane** and let the lane-scope rule (S6) combine them. Spend compute on seeds, lanes and ablations — not on re-rolling until a threshold is crossed.
:::

# The experiment lifecycle (per cell)

Every single training run follows the same seven steps. Print this; it is the checklist.

::: {.kill title="Run checklist — do these in order, every time"}
1. **Claim it.** In the shared sheet, set the cell's owner to you and status to `claimed`. If it is already claimed, pick another.
2. **Check the freeze.** The pre-registration for this card is committed and frozen, and you have its hash. The slab manifest hash is the current one. If either is missing, stop — see the stats lead.
3. **Launch** with the standard command (§7), tagged `lane/cell/seed`.
4. **Confirm the record.** The run wrote its run-record JSON and per-sample logits for V-dev, V-cal and B-gate. No logits → the run does not count; re-run.
5. **Mark done.** Set status to `done` and paste the W&B run URL and the V-dev macro-F1 (after C) into the sheet.
6. **Hand to analysis.** The stats lead picks up `done` cells for the bootstrap and the camera-ID probe; you do not self-grade.
7. **Deviations.** Anything that differed from the prereg (a crash, a changed batch size, a substituted checkpoint) goes in the **deviation log** with the date and whether data had been seen — never edit the prereg.
:::

# Coordination: logging and the shared sheet

**W&B.** Project `idl-g30-loop`. Run name = `{lane}/{cell}/s{seed}`, e.g. `L1/A+L+R/s3`. Tag every run with its track tag and its prereg id. Group by `{lane}/{cell}` so seeds collapse.

**The shared tracking sheet** (one row per run) is the team's live state. Columns:

`lane · cell · seed · owner · status · prereg_id · manifest_sha256 · lr_mult · v_dev_macroF1_afterC · gpu_hours · wandb_url · deviation?`

**The run-record JSON** (written by the trainer, assertion A4) carries the full detail:

`lane, cell, seed, track_tag, prereg_id, manifest_sha256, git_sha, proxy_schedule{epochs,resolution}, lr_multiplier, train_gpu_hours, search_gpu_hours, params_total, params_trainable, gmacs_per_image, peak_vram_gb, mean_iterates, labeled_images, v_dev_macro_f1_perseed_after_C, v_cal_macro_f1, logits_path`

**Standard launch command** (Modal; the entry point is built in WP4):
```bash
IWILD_GPU=A100 MODAL_ENVIRONMENT=main \
  modal run --detach scripts/modal_loop.py::cell_run \
    --lane L1 --cell A+L+R --seed 3 --lr-mult 1.0 --prereg prereg_X2_L1
```

**The deviation log** is one append-only file (`reports/ascollab/deviation_log.md`) with columns: Date · Card · What changed · Why · Data seen before the change? Everyone appends; no one edits prior rows.

::: {.eli5 title="Why the bookkeeping is not bureaucracy"}
Six people running four hundred trainings will, without a shared sheet, run the same cell twice, miss a seed, and argue about which threshold was agreed. The sheet and the frozen prereg are how a result stays a *result* instead of becoming a story we tell afterwards. The logits are the receipts: without them we cannot recompute anything.
:::

# Analysis and decisions

**Cadence.** A short weekly sync. The stats lead brings the decision table filled in with whatever stage is complete; lane leads bring their A/A numbers and any blockers.

**Per-claim verdict** (the stats lead runs this, not the person who ran the cell):

- **Primary readout:** per-seed V-dev macro-F1 after cross-fitted C, paired by seed.
- **Uncertainty:** camera-cluster bootstrap over the 16 V-dev cameras, B = 10,000, same resample across arms.
- **PASS (S1):** Δ̂_dev ≥ θ_eff, one-sided 95% camera lower bound > 0, all seeds positive, **and** V-cal confirms (Δ̂_cal ≥ θ_eff/2, ≥2/3 seeds). **FAIL:** upper bound < θ_eff. Else inconclusive.
- **Master check on every arm:** the camera-ID probe. The winning arm should *lower* it; a rise is a red flag reported next to the result.

**The decision table** (what we claim, given the outcome):

| OOD result | Camera-ID probe | We report |
|:---|:---|:---|
| Suppression arms win | Falls, tracks ranking | **NCS confirmed** — OOD by subtraction, probe as mechanism |
| Suppression arms win | Flat / rising | Working recipe, mechanism unknown — stated as the weaker claim |
| Capacity arm `U` wins | No drop | Capacity, not invariance — pivot the story |
| Nothing beats baseline | — | Below resolution (G2) or honest null |
| Only `L` non-inferior | Neutral | Efficiency result; no OOD claim |

**Gates as team checkpoints** (do not pass one without the owner signing off):

| Gate | Green when | Owner |
|:---|:---|:---|
| G0 | A1–A10 pass; `c` measured; lr frozen | Harness lead |
| G2 | θ_eff ≤ 2.0 at the chosen n | Stats lead |
| G5 | IR gap + confidence pattern reproduce on slabs | Data lead |
| G6 | X6 consistency holds | Lane lead |
| G7 | S1 passed and V-cal confirmed | Stats lead |

# Onboarding checklist (a new teammate's first hour)

::: {.note title="Day-one checklist"}
1. Read §1 of this runbook and the Compendium's Section 1 (the theory). That is enough to start.
2. Do §3 setup through `make lint` passing.
3. Run `python iwild/dataset.py verify` and `python scaffold/r0_checks.py` — both green.
4. Open the shared sheet; read the gate status; find an **unclaimed** cell at the current stage.
5. Post in the channel which role/lane you are taking.
6. Run one smoke cell locally end to end (one seed, short schedule) and confirm a run-record + logits landed.
7. Only then claim a real cell and follow the §6 checklist.
:::

# Quick reference

**Cells:** `000` plain · `A` aug · `L` loop · `R` restoration · `L+R` · `A+L` · `A+R` · `A+L+R` (the recipe) · `U+A`/`U+R+A` untied controls · `+PL` placebo · `O2 +P` · `C1 A+P` · `C2 untied+P` · `+K` · `+D` · `+crop` · `+bs` · `uatt`.

**Constants (never tuned):** T = 4, λ_R = 1.0, λ_K = 1.0, ρ = 0.8. lr = one of {0.5×, 1×, 2×}, chosen once on V-dev, frozen.

**Slabs:** A 194 (fit) · B-memory 24 / B-gate 25 (probes) · V-dev 16 (choose) · V-cal 16 (confirm once) · T 48 (locked).

**Thresholds:** θ_declared = 1.0 (S1), 0.5 (S2); θ_eff = max(θ_declared, 2·SE_AA); SE_AA = s·√(2/3), s floored at 0.30.

**Commands:**
```bash
make requirements-train                      # env
python iwild/dataset.py download && python iwild/dataset.py verify
python iwild/loop_manifest.py build          # slabs + hash
python -m iwild.data.build_boxes             # WP0.5 detector boxes
modal run --detach scripts/modal_loop.py::cell_run --lane L1 --cell A+L+R --seed 0
make lint                                    # before every commit
```

**Where to look:** science → the Compendium; this doc → how to run; the shared sheet → who owns what and what is done; the deviation log → anything that departed from plan.

::: {.caveat title="If you remember only one thing"}
Freeze the threshold before you run, save the logits, and let the camera-ID probe have the last word. Everything else is detail.
:::
