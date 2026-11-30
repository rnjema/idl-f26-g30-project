# Team Support Vector — iWildCam (IDL F26 · Group 30)

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

An attempt at scaling beyond the benchmark heights on the iWildCam Challenge:
wildlife camera-trap image classification under distribution shift, with a
classifier that knows when to say *"I don't know."*

## The project, explained like you're five

**The story.** Deep in the forest, hundreds of camera traps snap photos of wild
animals day and night. Scientists want a computer to look at each photo and say
which animal it is — because no human can label millions of pictures. The iWildCam
Challenge gives us photos from 323 real camera locations and 182 animal classes,
and the score that counts is **macro F1**: you have to be good at *every* animal,
not just the common ones.

**The problem.** Computers are champion memorizers. If one camera always points at
the same bush, the computer learns *"this bush = deer"* instead of learning what a
deer actually looks like. Move the camera to a new spot it has never seen, and the
computer gets confused — and worse, it stays **confidently wrong**. It never raises
its hand to say *"I'm not sure."*

**What we're building.** We're teaching a vision-language model (CLIP) two good
habits:

1. **Look at the animal, not the scenery** — fine-tune it so it still works at
   brand-new camera locations it has never seen (the field calls this
   *out-of-distribution generalization*).
2. **Know when it doesn't know** — instead of always guessing, it can abstain, and
   we measure how honest it is when it does (*selective classification*).

Our active research lane is **NCS (Nuisance-Channel Suppression)**: think of it as
fitting the model with blinders. We show it each photo in different ways — full
frame, animal crop, background-suppressed — and test whether blocking the
background channel stops it from memorizing scenery, so it generalizes and
abstains more honestly.

**How we make sure we're not fooling ourselves.** Good science is the real
deliverable here, so the whole repo is built around *not lying to ourselves*:

- **Hidden flashcards:** some cameras are kept out of training entirely, so the
  test really measures "new place" skill. Splits are camera-disjoint and checked
  by assertions — no camera may leak across.
- **A lie detector:** a 194-way *camera-ID probe* tries to guess **which camera** a
  photo came from just by looking at the model's internal representation. If it
  can, the model is still peeking at the background — experiment falsified.
- **Predictions written in ink:** kill conditions and thresholds are frozen
  *before* the first run of each experiment card and can only change through a
  logged deviation. The final test slab (48 cameras) stays sealed until one
  locked evaluation.
- **Every run leaves evidence:** a 19-field run record plus per-sample logits —
  a run without its logits doesn't count.

**What we've done so far.**

- Reproduced **AutoFT**, the #1 recipe on the official iWildCam leaderboard, as
  our starting baseline (Optuna-tuned learned loss weights on top of FLYP
  fine-tuning), with faithful quirks and documented deviations.
- Built the **leakage-free slab manifest**: 323 cameras partitioned into
  train / memory / gate / dev / calibration / sealed-test, hash-locked.
- Staged the heavy training on **AWS spot-GPU instances** (with Modal, Kaggle and
  Colab as overflow lanes), so the science doesn't depend on one laptop — the
  launcher survives preemptions, adopts live instances, and waits out GPU quotas.
- Ran **MegaDetector over all 144,770 train+val images** to draw a box around the
  animal in every photo — **100% coverage**, the gate for all future "+crop"
  cells.
- Built an **evaluation harness with a self-test**: macro F1, selective risk at
  fixed coverage (AURC), the camera-ID lie detector, and RankMe representation
  stats — one command re-checks that the harness itself is honest.
- Wrote the **midterm report** (LaTeX source and PDF in `reports/midterm/`).

**Why it matters.** A model that knows when it's unsure is a model you can trust
in the wild — literally. Conservation alerts driven by camera traps protect
endangered species and catch poaching early. A confident wrong answer wastes a
ranger's day; an honest *"I'm not sure, please look"* sends a human to the right
place. That is the kind of AI worth building — and it's the skill the next
generation of deployed models needs everywhere.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│   ├── absgd          <- Standalone Marimo notebooks: ABSGD ResNet-50 replication (setup/train/results)
│   ├── sclr           <- Standalone Marimo notebooks: DFN ViT-H/14 fine-tune + likelihood-ratio selectors
│   └── illum1         <- Standalone Marimo notebooks (Molab): ILLUM1 card smoke/EDA —
│                         setup + component demo, arms A–E smoke runner, readout + probes
│   └── cropclip       <- Standalone Marimo port of crop-clip/03_train_ViT-L.ipynb (whole vs crop runs)
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         iwild and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   ├── figures        <- Generated graphics and figures to be used in reporting
│   └── midterm        <- Midterm report: LaTeX source, figures, provenance, submission package
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
├── scripts
│   ├── modal_autoft.py <- Modal app: persistent data/checkpoint volumes + W&B, no session limits
│   └── aws             <- AWS spot-GPU launcher (launch.py, bootstrap.sh, ingest.sh) — see
│                         reports/ascollab/aws_setup_runbook.md
│
└── iwild   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes iwild a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── loop_manifest.py        <- NCS slab manifest (camera-disjoint A/B/V-dev/V-cal/T) + hash
    │
    ├── eval                    <- NCS evaluation bundle: falsify_eval (tau cross-fit, macro-F1,
    │                              camera-ID probe, RankMe), camera bootstrap, self-test CLI
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling
    │   ├── __init__.py
    │   ├── autoft.py             <- AutoFT Optuna outer loop + fine-tuning routines
    │   ├── autoft_model.py       <- CLIP wrapper, zero-shot head, checkpoint IO
    │   ├── autoft_data.py        <- WILDS split datasets, FLYP CSV dataset, OOD-HP subset
    │   ├── autoft_losses.py      <- AutoFT's 9 learned loss terms
    │   ├── autoft_wandb.py       <- Optional Weights & Biases logging (no-op without a key)
    │   ├── autoft_hparams_iwildcam.json <- Pre-learned loss weights/lr/wd (AutoFT paper)
    │   ├── iwildcam_metadata/    <- y -> species mapping (labels.csv)
    │   ├── loopkit.py            <- NCS loop/untied backbone adapters (GroupNorm, zero-init)
    │   ├── cells.py              <- NCS cell registry (000/A/L/R/.../U+R+A/placebo) + module A
    │   ├── cell_train.py         <- NCS cell trainer CLI (run record, logits, eval bundle, resume)
    │   ├── predict.py            <- Code to run model inference with trained models
    │   └── train.py              <- CLI: zeroshot / autoft / flyp / eval / wisefmt
    │
    └── plots.py                <- Code to create visualizations
```

--------

## Running on Modal (cloud GPUs, persistent volumes)

`scripts/modal_autoft.py` runs the same staged pipeline on Modal without Colab's
session limits. Data lives on the `iwildcam-data` volume (downloaded once), all
checkpoints on the `iwildcam-ckpts` volume (per-epoch resume survives preemption;
volumes are committed every 10 min inside the job), and W&B reporting is identical to
local/Colab — runs are named after the leaderboard entry (`AutoFT-<arch>-iWildCam-<run>`)
with the entry's paper/leaderboard config in `wandb.run.config.submission`.

```bash
pip install modal && modal setup
modal secret create wandb WANDB_API_KEY=... WANDB_PROJECT=... WANDB_ENTITY=...
# optional isolated world: modal environment create dev &&
#   modal secret create --environment dev wandb ... (then select it with
#   `modal run -e dev` or MODAL_ENVIRONMENT=dev)
modal run scripts/modal_autoft.py::download_data                      # once, CPU
IWILD_GPU=A100 modal run --detach scripts/modal_autoft.py::autoft_stage --stage hopt --run-name autoft_vitb16_official
IWILD_GPU=A100 modal run --detach scripts/modal_autoft.py::autoft_stage --stage ft   --run-name autoft_vitb16_official
```

Add `--detach` to release the terminal instantly (the job runs remotely;
watch it live in W&B or via `modal container list` / `modal container logs <id>`).
GPU type is the `IWILD_GPU` env var (A100 default; A100-80GB / L4 / T4 valid) —
`modal run` has no `--gpu` flag. Jobs are capped at 24 h — when a
stage hits the cap, re-launch the same command and `--resume` continues from the last
committed epoch.

Paths are steered by `IWILD_DATA_DIR` / `IWILD_MODELS_DIR` / `IWILD_REPORTS_DIR`
(see `iwild/config.py`), which the app points at the mounted volumes.
