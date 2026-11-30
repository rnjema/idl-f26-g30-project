import marimo
import marimo as mo                 # user convention: before app = ...

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # 03 · Fine-tune OpenAI CLIP ViT-L/14 @ 336 on whole photos (run A) or crops (run B)

        | | |
        |---|---|
        | **Experiment(s)** | Crop-CLIP plan (`crop-clip/experiment-plan.md`, sections 4 and 6): **T4** = run A (`MODE=whole`), **T7** = run B (`MODE=crop`), on the AutoFT backbone (OpenAI ViT-L/14 @ 336) |
        | **Paper / report** | Crop-CLIP ablation rows A vs B (ViT-L/14); feeds notebook 04 (τ / rule / logit-adjustment tuning, OOD test scored once there) |
        | **Env** | Marimo GPU machine (default kernel). Installs only what is missing: `open_clip_torch`, `huggingface_hub`, `wandb`, `matplotlib`, `pillow`, `tqdm` |
        | **Inputs** | iWildCam v2.0 (HF mirror `emmilly/iwildcam-wilds-v2`, pinned + hashed; reuses `~/absgd-iwildcam/data` or `~/sclr-iwildcam/data` if already there). Crop index = W&B artifact `crop-index` (notebook 02). Crop cache: reused if complete under `WORK_DIR/crops/pad20_px378/`, otherwise built here (CPU, ~10-20 min) |
        | **Outputs** | Local `WORK_DIR/runs/<run>/` (`WORK_DIR` = `$CROPCLIP_WORK_ROOT`, default `~/cropclip`): `last.pt`, `best_model.pt`, `best.json`, `metrics.csv`, `logits/epochNN.npz`, `eval_items.csv.gz`, `train_summary.json`. W&B `team-support-vectors-idlf26/iwilds` (CoreWeave Forge), group `crop-clip`, run id = run name `cropclip-03-train-<A\|B>-<mode>-vitl14-s<seed>`; artifacts `cropclip-vallogits-<tag>`, `cropclip-model-<tag>` (+ `cropclip-testlogits-<tag>` if enabled) |
        | **Keys** | KEYS cell below, or `WANDB_API_KEY` (+ optional `HF_TOKEN`) environment variables. Put the placeholders back before exporting or sharing |
        | **How to run** | Smoke test first (default, ~5-10 min): `mkdir -p ~/cropclip/logs && nohup python 03_train_ViT-L.py > ~/cropclip/logs/03_vitl_smoke.log 2>&1 &`. Real runs (no file edits needed): `CROPCLIP_SMOKE=0 CROPCLIP_MODE=whole nohup python 03_train_ViT-L.py > ~/cropclip/logs/03_vitl_A.log 2>&1 &` and `CROPCLIP_SMOKE=0 CROPCLIP_MODE=crop nohup python 03_train_ViT-L.py > ~/cropclip/logs/03_vitl_B.log 2>&1 &` (one after the other on one GPU). Follow with `tail -f`. Interactive: open in Marimo and run all; while editing set **Settings → Runtime → on cell change: lazy** |
        | **Memory / batch notes** | Batch 64, bf16 autocast, gradient checkpointing, AdamW fp32 states. ViT-L/14@336 is ~2.6x cheaper than the ViT-H copy; if you get OOM, lower `BATCH_SIZE` (and say so in the report) |
        | **Resume after a crash** | Run the same command again. `last.pt` (model, optimizer, schedule, RNG, history) is written after every epoch, so training continues after the last finished epoch (the epoch in progress is redone). The W&B run continues under the same id. A lock file refuses a second live process on the same run |
        | **Runtime** | Smoke ~5-10 min. Full run: the first progress line prints images/s and the estimate; expect several hours for 10 epochs + per-epoch evaluation |
        | **Forked from** | `crop-clip/03_train_ViT-L.ipynb` (team repo `main` @ `332f82f`). Same recipe, data, metrics and artifacts. Changes: Marimo `.py`; `common.py` embedded (no git clone); `MODE` / `SMOKE` / `SEED` from env vars; W&B fixed id + `resume="allow"`; run lock; NaN-loss guard; explicit cell dependencies; figures via `mo.image`; data/work dirs default under `~` instead of the current directory |

        **Recipe** (identical to the source notebook): full fine-tune, head initialised from the zero-shot text
        embeddings (2 templates, scale 100), AdamW lr 1e-5, wd 0.1, 500 warmup steps then cosine, 10 epochs,
        batch 64, bf16, gradient checkpointing, clip 1.0; augmentation = random resized crop (0.9-1) + flip.
        Model selection = best **OOD-val macro F1** epoch. **OOD test is never scored here.**
        """
    )
    return


@app.cell
def _(os):
    # ══════════════ KEYS: paste yours between the quotes (only if not already set as environment variables) ══════════════
    WANDB_API_KEY = "wandb_YOUR_KEY_HERE"    # ← W&B API key (team-support-vectors-idlf26 on CoreWeave Forge)
    HF_TOKEN = "hf_YOUR_TOKEN_HERE"          # ← optional: HF read token (only needed if the dataset mirror asks for one)
    # ════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
    # Exported .ipynb files keep whatever is pasted above: put the placeholders back before sharing a file.
    if "YOUR_KEY" in WANDB_API_KEY:
        WANDB_API_KEY = os.environ.get("WANDB_API_KEY", "")
    if "YOUR_TOKEN" in HF_TOKEN:
        HF_TOKEN = os.environ.get("HF_TOKEN", "")
    if WANDB_API_KEY:
        os.environ["WANDB_API_KEY"] = WANDB_API_KEY
    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN
    WANDB_KEY_SET = bool(WANDB_API_KEY)
    print(f"WANDB_API_KEY set: {WANDB_KEY_SET} | HF_TOKEN set: {bool(HF_TOKEN)}")
    return (WANDB_KEY_SET,)


@app.cell
def _():
    import importlib
    import importlib.util
    import io
    import json
    import math
    import os
    from pathlib import Path
    import random
    import shutil
    import subprocess
    import sys
    import time
    return Path, importlib, io, json, math, os, random, shutil, subprocess, sys, time


@app.cell
def _(Path, WANDB_KEY_SET, os):
    # ─────────── main switches (env vars override, so unattended runs need no edits) ───────────
    MODE = os.environ.get("CROPCLIP_MODE", "crop")  # "whole" = run A (baseline), "crop" = run B
    SMOKE = os.environ.get("CROPCLIP_SMOKE", "1") != "0"  # True = quick test (30 steps, 512 eval photos, no uploads)
    SEED = int(os.environ.get("CROPCLIP_SEED", "0"))
    USE_WANDB = os.environ.get("CROPCLIP_USE_WANDB", "1") != "0"  # False = local only
    WANDB_BASE_URL = "https://api.forge.coreweave.com"  # team W&B server (CoreWeave Forge)
    assert MODE in ("whole", "crop"), MODE
    RUN_TAG = "B" if MODE == "crop" else "A"  # ablation row (plan section 6)

    # Backbone of this notebook copy (03_train_ViT-H = DFN ViT-H/14 @ 378, 03_train_ViT-L = OpenAI ViT-L/14 @ 336)
    BACKBONE = "vitl14"
    MODEL_NAME = "ViT-L-14-336"
    PRETRAINED = "openai"
    IMAGE_SIZE = 336

    # Recipe (plan section 4, identical for both backbones)
    TEMPLATES = ["a photo of {}.", "{} in the wild."]  # zero-shot head init (same prompts as G0)
    HEAD_INIT_SCALE = 100.0  # head = scale * text embeddings (standard CLIP temperature)
    EPOCHS = 10
    BATCH_SIZE = 64
    LR = 1e-5
    WEIGHT_DECAY = 0.1
    WARMUP_STEPS = 500
    GRAD_CLIP = 1.0
    LABEL_SMOOTHING = 0.0
    RRC_SCALE = (0.9, 1.0)  # random resized crop: fraction of the (squashed) image kept
    EVAL_BATCH = 128
    LOADER_WORKERS = max(1, min(16, (os.cpu_count() or 2) - 1))

    # Crop mode (plan section 4, notebook 02 findings)
    TAU_TRAIN = 0.3  # species crops: boxes at or above this confidence
    MAX_CROPS_PER_PHOTO = 3  # the most confident boxes of a photo only, so herds don't dominate
    EMPTY_CONF_MAX = 0.8  # boxes on empty photos above this are mostly mislabelled animals: left out
    SELECT_TAU = 0.3  # photo-level evaluation during training: no box >= tau -> empty
    SELECT_RULE = "mean"  # "mean" = softmax average over boxes (G0 best), "top" = most confident box
    BLANK_BARS = 0.0  # >0: blank this fraction of the photo height at top and bottom (camera info bars)

    # Crop cache: the same crops as notebook 02 (built below if this machine doesn't have them)
    CACHE_PAD = 0.2
    CACHE_SIZE = 378  # cached at 378 px for every backbone; resized to IMAGE_SIZE when loaded
    CACHE_QUALITY = 95
    CACHE_CHUNK = 2000  # photos per resumable cache chunk

    # Outputs
    UPLOAD_MODEL = True  # best_model.pt (~1.3 GB) as a W&B artifact at the end
    EXPORT_TEST_LOGITS = os.environ.get("CROPCLIP_EXPORT_TEST_LOGITS", "0") == "1"  # for 04 to score once
    TQDM_INTERVAL = 30.0  # seconds between progress-bar refreshes (keeps nohup logs short)

    if SMOKE:
        EPOCHS, UPLOAD_MODEL, EXPORT_TEST_LOGITS = 1, False, False
    SMOKE_TRAIN_STEPS, SMOKE_EVAL_PHOTOS = 30, 512
    RUN_TAG_FULL = f"{RUN_TAG}-{MODE}-{BACKBONE}-s{SEED}"  # also the W&B artifact tag
    RUN_NAME = f"cropclip-03-train-{RUN_TAG_FULL}" + ("-smoke" if SMOKE else "")

    # Where data and outputs live (absolute, so it doesn't matter which folder nohup starts in)
    if "CROPCLIP_DATA_ROOT" not in os.environ:
        _existing = [Path.home() / "absgd-iwildcam" / "data", Path.home() / "sclr-iwildcam" / "data"]
        _found = next((_p for _p in _existing if (_p / "iwildcam_v2.0" / "metadata.csv").is_file()), None)
        os.environ["CROPCLIP_DATA_ROOT"] = str(_found or Path.home() / "cropclip" / "data")
    os.environ.setdefault("CROPCLIP_WORK_ROOT", str(Path.home() / "cropclip"))
    os.environ["WANDB_BASE_URL"] = WANDB_BASE_URL
    if USE_WANDB and not WANDB_KEY_SET:
        print("No W&B key found: running without W&B (results are still saved locally).")
        USE_WANDB = False
    print(f"run {RUN_NAME} | {MODEL_NAME} / {PRETRAINED} @ {IMAGE_SIZE} | mode {MODE} | seed {SEED} | "
          f"smoke {SMOKE} | workers {LOADER_WORKERS} | W&B {USE_WANDB}")
    print("data root:", os.environ["CROPCLIP_DATA_ROOT"], "| work root:", os.environ["CROPCLIP_WORK_ROOT"])
    return (
        BACKBONE,
        BATCH_SIZE,
        BLANK_BARS,
        CACHE_CHUNK,
        CACHE_PAD,
        CACHE_QUALITY,
        CACHE_SIZE,
        EMPTY_CONF_MAX,
        EPOCHS,
        EVAL_BATCH,
        EXPORT_TEST_LOGITS,
        GRAD_CLIP,
        HEAD_INIT_SCALE,
        IMAGE_SIZE,
        LABEL_SMOOTHING,
        LOADER_WORKERS,
        LR,
        MAX_CROPS_PER_PHOTO,
        MODE,
        MODEL_NAME,
        PRETRAINED,
        RRC_SCALE,
        RUN_NAME,
        RUN_TAG,
        RUN_TAG_FULL,
        SEED,
        SELECT_RULE,
        SELECT_TAU,
        SMOKE,
        SMOKE_EVAL_PHOTOS,
        SMOKE_TRAIN_STEPS,
        TAU_TRAIN,
        TEMPLATES,
        TQDM_INTERVAL,
        UPLOAD_MODEL,
        USE_WANDB,
        WANDB_BASE_URL,
        WARMUP_STEPS,
        WEIGHT_DECAY,
    )


@app.cell
def _(Path, WANDB_BASE_URL, importlib, sys):
    # Shared code: crop-clip/common.py from the team repo, embedded so this file runs on its own.
    # Never hand-edit the base64 block: regenerate it from crop-clip/common.py instead.
    import base64 as _b64

    COMMON_SOURCE = {"file": "crop-clip/common.py", "commit": "332f82fbe8d39c272493e1052324d0d99d46987e"}
    _COMMON_B64 = (
        "IiIiU2hhcmVkIGhlbHBlcnMgZm9yIHRoZSBDcm9wLUNMSVAgbm90ZWJvb2tzIChjcm9wLWNsaXAvKi5pcHluYikuCgpQbGFp"
        "biwgcmVhZGFibGUgUHl0aG9uIG9uIHB1cnBvc2U6IGV2ZXJ5IG5vdGVib29rIGltcG9ydHMgdGhpcyBmaWxlLCBzbyB0aGUg"
        "ZGF0YSBsb2FkaW5nLAptZXRyaWNzIGFuZCBNZWdhRGV0ZWN0b3IgYm9va2tlZXBpbmcgYXJlIGRlZmluZWQgb25jZSBhbmQg"
        "cmV2aWV3ZWQgb25jZS4KCkNvbnRlbnRzCi0gY29uc3RhbnRzIChjbGFzc2VzLCBzcGxpdHMsIGRhdGFzZXQgbWlycm9yLCBN"
        "ZWdhRGV0ZWN0b3IgcmVsZWFzZSkKLSBwYXRocwotIGRhdGFzZXQgZG93bmxvYWQgKyB2ZXJpZmljYXRpb24KLSBtZXRhZGF0"
        "YSBsb2FkaW5nICsgcHJvdG9jb2wgY2hlY2tzIChzcGxpdCBzaXplcywgMTgyIGNsYXNzZXMsIGNhbWVyYS1kaXNqb2ludCBz"
        "cGxpdHMpCi0gcGVyLWltYWdlIHN0YXRpc3RpY3MgKHNpemUsIGJyaWdodG5lc3MsIGNvbG91cmZ1bG5lc3MsIGluZnJhcmVk"
        "IGZsYWcpCi0gbWV0cmljcyAoV0lMRFMgbWFjcm8gRjEsIGFjY3VyYWN5KQotIE1lZ2FEZXRlY3RvciBoZWxwZXJzIChzaGFy"
        "ZGluZywgcmVzdWx0IHJvd3MsIHNxdWFyZSBwYWRkZWQgY3JvcHMpCi0gV2VpZ2h0cyAmIEJpYXNlcyBoZWxwZXJzIChydW5z"
        "LCBhcnRpZmFjdHMpCiIiIgoKZnJvbSBfX2Z1dHVyZV9fIGltcG9ydCBhbm5vdGF0aW9ucwoKaW1wb3J0IGhhc2hsaWIKaW1w"
        "b3J0IGpzb24KaW1wb3J0IG9zCmZyb20gcGF0aGxpYiBpbXBvcnQgUGF0aAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgdGFy"
        "ZmlsZQppbXBvcnQgdGltZQoKaW1wb3J0IG51bXB5IGFzIG5wCmltcG9ydCBwYW5kYXMgYXMgcGQKCiMg4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSAIGNvbnN0YW50cyDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDi"
        "lIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIDilIAKCk5fQ0xBU1NFUyA9IDE4MiAg"
        "IyBXSUxEUyB2Mi4wIGNsYXNzZXMgYXJlIHkgPSAwLi4xODEuIGNhdGVnb3JpZXMuY3N2IGhhcyBleHRyYSBjYXRhbG9nIHJv"
        "d3MKRU1QVFlfWSA9IDAgICMgKHkgdXAgdG8gOTk5OTkpOiBuZXZlciB1c2UgbGVuKGNhdGVnb3JpZXMpIGFzIHRoZSBjbGFz"
        "cyBjb3VudC4KU1BMSVRTID0gKCJ0cmFpbiIsICJpZF92YWwiLCAidmFsIiwgImlkX3Rlc3QiLCAidGVzdCIpCk9PRF9TUExJ"
        "VFMgPSAoInRyYWluIiwgInZhbCIsICJ0ZXN0IikgICMgY2FtZXJhLWRpc2pvaW50IHNsYWJzCkVYUEVDVEVEX1NQTElUX1NJ"
        "WkVTID0gewogICAgInRyYWluIjogMTI5XzgwOSwKICAgICJ2YWwiOiAxNF85NjEsCiAgICAidGVzdCI6IDQyXzc5MSwKICAg"
        "ICJpZF92YWwiOiA3XzMxNCwKICAgICJpZF90ZXN0IjogOF8xNTQsCn0KRVhQRUNURURfQ0FNRVJBUyA9IHsidHJhaW4iOiAy"
        "NDMsICJ2YWwiOiAzMiwgInRlc3QiOiA0OH0KU1BMSVRfTEFCRUxTID0gewogICAgInRyYWluIjogIlRyYWluIiwKICAgICJp"
        "ZF92YWwiOiAiSUQgdmFsIiwKICAgICJ2YWwiOiAiT09EIHZhbCIsCiAgICAiaWRfdGVzdCI6ICJJRCB0ZXN0IiwKICAgICJ0"
        "ZXN0IjogIk9PRCB0ZXN0IiwKfQoKIyBUZWFtIG1pcnJvciBvZiB0aGUgb2ZmaWNpYWwgV0lMRFMgaVdpbGRDYW0gdjIuMCBh"
        "cmNoaXZlICh1bm1vZGlmaWVkIGNvcHkpLCBwaW5uZWQgYW5kIGhhc2hlZC4KTUlSUk9SX1JFUE8gPSAiZW1taWxseS9pd2ls"
        "ZGNhbS13aWxkcy12MiIKTUlSUk9SX1JFVklTSU9OID0gIjFjMDFiMzIxZDQ0NGFhOGExNWUwYmM3YTAyMDRkOGM2NTU5Yzhj"
        "NWIiCkFSQ0hJVkVfTkFNRSA9ICJpd2lsZGNhbV92Mi4wLnRhci5neiIKQVJDSElWRV9TSEEyNTYgPSAiMDVjODcyZjQ2ZWVl"
        "NDQzMTVmNzliYzkwZjQwOThjNjlhZTM3OTlhMmI5NTExNmRiMDIyOTJlYTFiNGUzNzBkMiIKQVJDSElWRV9CWVRFUyA9IDEx"
        "Xzk1N180MTVfNDczCk1FVEFEQVRBX01ENSA9ICJhYjQ5MDVlZTQwYWM0NWFiNjZkZGIxNzZkNDczYTRiNCIKCiMgTWVnYURl"
        "dGVjdG9yIHY1YSwgb2ZmaWNpYWwgcmVsZWFzZSAoQmVlcnksIE1vcnJpcyAmIFlhbmcgMjAxOTsgWU9MT3Y1IGFyY2hpdGVj"
        "dHVyZSkuCk1EX1ZFUlNJT04gPSAidjVhLjAuMCIKTURfV0VJR0hUU19VUkwgPSAiaHR0cHM6Ly9naXRodWIuY29tL2FnZW50"
        "bW9ycmlzL01lZ2FEZXRlY3Rvci9yZWxlYXNlcy9kb3dubG9hZC92NS4wL21kX3Y1YS4wLjAucHQiCk1EX1dFSUdIVFNfTUQ1"
        "ID0gImVjMWQ3NjAzZWM4Y2Y2NDJkNmUwY2QwMDhiYTJiZThjIiAgIyBhcyBsaXN0ZWQgYnkgdGhlIG1lZ2FkZXRlY3RvciBw"
        "YWNrYWdlCk1EX0lNQUdFX1NJWkUgPSAxMjgwICAjIHY1YSdzIG5hdGl2ZSBpbmZlcmVuY2Ugc2l6ZSAobG9uZyBzaWRlKQpN"
        "RF9DQVRFR09SSUVTID0geyIxIjogImFuaW1hbCIsICIyIjogInBlcnNvbiIsICIzIjogInZlaGljbGUifQpNRF9DT05GX0ZM"
        "T09SID0gMC4wMDUgICMga2VlcCBuZWFybHkgZXZlcnkgY2FuZGlkYXRlOyByZWFsIHRocmVzaG9sZHMgYXJlIHR1bmVkIG9u"
        "IE9PRCB2YWwKCiMgSW5mcmFyZWQgKG5pZ2h0KSBmcmFtZXMgYXJlIGdyYXlzY2FsZTogdGhlaXIgY29sb3VyIGNoYW5uZWxz"
        "IGFyZSBhbG1vc3QgaWRlbnRpY2FsLgpJUl9DT0xPVVJGVUxORVNTX01BWCA9IDMuMCAgIyBtZWFuIHxtYXgtbWlufCBvdmVy"
        "IFJHQiBjaGFubmVscywgMC0yNTUgc2NhbGU7IGNoZWNrIHRoZSBoaXN0b2dyYW0KCiMgTG9jYWwgdGVzdHMgb25seTogbGV0"
        "cyB0aGUgbm90ZWJvb2tzIHJ1biBvbiBhIHRpbnkgZmFrZSBkYXRhc2V0IChza2lwcyB0aGUgZXhhY3Qtc2l6ZSBjaGVja3Mp"
        "LgpGQUtFX0RBVEEgPSBvcy5lbnZpcm9uLmdldCgiQ1JPUENMSVBfQUxMT1dfRkFLRV9EQVRBIikgPT0gIjEiCgpXQU5EQl9F"
        "TlRJVFkgPSBvcy5lbnZpcm9uLmdldCgiV0FOREJfRU5USVRZIiwgInRlYW0tc3VwcG9ydC12ZWN0b3JzLWlkbGYyNiIpCldB"
        "TkRCX1BST0pFQ1QgPSBvcy5lbnZpcm9uLmdldCgiV0FOREJfUFJPSkVDVCIsICJpd2lsZHMiKQpXQU5EQl9HUk9VUCA9ICJj"
        "cm9wLWNsaXAiCiMgVGhlIHRlYW0gVyZCIG1vdmVkIHRvIENvcmVXZWF2ZSBGb3JnZTsgZXZlcnkgcnVuIGFuZCBhcnRpZmFj"
        "dCBnb2VzIHRoZXJlLgpXQU5EQl9CQVNFX1VSTCA9IG9zLmVudmlyb24uZ2V0KCJXQU5EQl9CQVNFX1VSTCIsICJodHRwczov"
        "L2FwaS5mb3JnZS5jb3Jld2VhdmUuY29tIikKCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSAIHBhdGhzIOKU"
        "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
        "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgAoKCmRlZiBkYXRhX3Jvb3QoKSAtPiBQYXRoOgogICAgIiIiRm9sZGVy"
        "IGhvbGRpbmcgaXdpbGRjYW1fdjIuMC8gKGRlZmF1bHQgLi9kYXRhLCB0aGUgc2FtZSBwbGFjZSB0aGUgWU9MTy1DTElQIG5v"
        "dGVib29rcyB1c2VkKS4iIiIKICAgIHJldHVybiBQYXRoKG9zLmVudmlyb24uZ2V0KCJDUk9QQ0xJUF9EQVRBX1JPT1QiLCBQ"
        "YXRoLmN3ZCgpIC8gImRhdGEiKSkuZXhwYW5kdXNlcigpLnJlc29sdmUoKQoKCmRlZiB3b3JrX3Jvb3QoKSAtPiBQYXRoOgog"
        "ICAgIiIiRm9sZGVyIGZvciBldmVyeXRoaW5nIENyb3AtQ0xJUCB3cml0ZXMgKGZpZ3VyZXMsIGJveGVzLCBjcm9wcywgY2hl"
        "Y2twb2ludHMpLiIiIgogICAgcm9vdCA9IFBhdGgob3MuZW52aXJvbi5nZXQoIkNST1BDTElQX1dPUktfUk9PVCIsIGRhdGFf"
        "cm9vdCgpIC8gImNyb3BjbGlwIikpLmV4cGFuZHVzZXIoKQogICAgcm9vdC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29r"
        "PVRydWUpCiAgICByZXR1cm4gcm9vdC5yZXNvbHZlKCkKCgpkZWYgZGF0YXNldF9kaXIoKSAtPiBQYXRoOgogICAgcmV0dXJu"
        "IGRhdGFfcm9vdCgpIC8gIml3aWxkY2FtX3YyLjAiCgoKZGVmIGltYWdlX3BhdGgoZHNfZGlyOiBQYXRoLCBmaWxlbmFtZTog"
        "c3RyKSAtPiBQYXRoOgogICAgIiIiV0lMRFMga2VlcHMgZXZlcnkgc3BsaXQncyBpbWFnZXMgaW4gaXdpbGRjYW1fdjIuMC90"
        "cmFpbi8gKHRoZSBzcGxpdCBsaXZlcyBpbiBtZXRhZGF0YS5jc3YpLiIiIgogICAgcmV0dXJuIFBhdGgoZHNfZGlyKSAvICJ0"
        "cmFpbiIgLyBmaWxlbmFtZQoKCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSAIGRhdGFzZXQgZG93bmxvYWQgKyBjaGVja3Mg4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACgoKZGVmIGZpbGVf"
        "bWQ1KHBhdGg6IFBhdGgpIC0+IHN0cjoKICAgIHJldHVybiBoYXNobGliLm1kNShQYXRoKHBhdGgpLnJlYWRfYnl0ZXMoKSku"
        "aGV4ZGlnZXN0KCkKCgpkZWYgZmlsZV9zaGEyNTYocGF0aDogUGF0aCwgY2h1bms6IGludCA9IDEgPDwgMjQpIC0+IHN0cjoK"
        "ICAgIGRpZ2VzdCA9IGhhc2hsaWIuc2hhMjU2KCkKICAgIHdpdGggb3BlbihwYXRoLCAicmIiKSBhcyBoYW5kbGU6CiAgICAg"
        "ICAgZm9yIGJsb2NrIGluIGl0ZXIobGFtYmRhOiBoYW5kbGUucmVhZChjaHVuayksIGIiIik6CiAgICAgICAgICAgIGRpZ2Vz"
        "dC51cGRhdGUoYmxvY2spCiAgICByZXR1cm4gZGlnZXN0LmhleGRpZ2VzdCgpCgoKZGVmIF9kYXRhc2V0X2xvb2tzX2NvbXBs"
        "ZXRlKGRzX2RpcjogUGF0aCkgLT4gYm9vbDoKICAgIHJldHVybiAoCiAgICAgICAgKGRzX2RpciAvICJtZXRhZGF0YS5jc3Yi"
        "KS5pc19maWxlKCkKICAgICAgICBhbmQgKGRzX2RpciAvICJjYXRlZ29yaWVzLmNzdiIpLmlzX2ZpbGUoKQogICAgICAgIGFu"
        "ZCAoZHNfZGlyIC8gInRyYWluIikuaXNfZGlyKCkKICAgICkKCgpkZWYgZW5zdXJlX2RhdGFzZXQoZHNfZGlyOiBQYXRoIHwg"
        "Tm9uZSA9IE5vbmUsIGtlZXBfYXJjaGl2ZTogYm9vbCA9IEZhbHNlKSAtPiBQYXRoOgogICAgIiIiUmV0dXJuIGEgdmVyaWZp"
        "ZWQgaXdpbGRjYW1fdjIuMC8gZm9sZGVyLCBkb3dubG9hZGluZyB0aGUgcGlubmVkIG1pcnJvciBhcmNoaXZlIGlmIG5lZWRl"
        "ZC4KCiAgICBSZXVzZXMgYW4gZXhpc3RpbmcgZXh0cmFjdGlvbiAoZS5nLiBmcm9tIHRoZSBZT0xPLUNMSVAgbm90ZWJvb2tz"
        "KSB3aGVuIGl0cyBtZXRhZGF0YSBtYXRjaGVzLgogICAgQ2hlY2tzOiBhcmNoaXZlIHNpemUgKyBTSEEtMjU2LCBtZXRhZGF0"
        "YS5jc3YgTUQ1LCBvZmZpY2lhbCBzcGxpdCBzaXplcywgc2FtcGxlIGltYWdlIGRlY29kZXMuCiAgICAiIiIKICAgIGRzX2Rp"
        "ciA9IFBhdGgoZHNfZGlyIG9yIGRhdGFzZXRfZGlyKCkpCiAgICBtYXJrZXIgPSBkc19kaXIgLyAiLmNyb3BjbGlwX3Zlcmlm"
        "aWVkLmpzb24iCiAgICBpZiBtYXJrZXIuaXNfZmlsZSgpIGFuZCBfZGF0YXNldF9sb29rc19jb21wbGV0ZShkc19kaXIpOgog"
        "ICAgICAgIHJldHVybiBkc19kaXIKICAgIGlmIG5vdCBfZGF0YXNldF9sb29rc19jb21wbGV0ZShkc19kaXIpOgogICAgICAg"
        "IGZyb20gaHVnZ2luZ2ZhY2VfaHViIGltcG9ydCBoZl9odWJfZG93bmxvYWQKCiAgICAgICAgZHNfZGlyLnBhcmVudC5ta2Rp"
        "cihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCiAgICAgICAgcHJpbnQoZiJbZGF0YV0gZG93bmxvYWRpbmcge01JUlJP"
        "Ul9SRVBPfUB7TUlSUk9SX1JFVklTSU9OWzo4XX0gLyB7QVJDSElWRV9OQU1FfSAofjEyIEdCKSIpCiAgICAgICAgYXJjaGl2"
        "ZSA9IFBhdGgoCiAgICAgICAgICAgIGhmX2h1Yl9kb3dubG9hZCgKICAgICAgICAgICAgICAgIHJlcG9faWQ9TUlSUk9SX1JF"
        "UE8sCiAgICAgICAgICAgICAgICBmaWxlbmFtZT1BUkNISVZFX05BTUUsCiAgICAgICAgICAgICAgICByZXBvX3R5cGU9ImRh"
        "dGFzZXQiLAogICAgICAgICAgICAgICAgcmV2aXNpb249TUlSUk9SX1JFVklTSU9OLAogICAgICAgICAgICAgICAgbG9jYWxf"
        "ZGlyPXN0cihkc19kaXIucGFyZW50KSwKICAgICAgICAgICAgKQogICAgICAgICkKICAgICAgICBzaXplID0gYXJjaGl2ZS5z"
        "dGF0KCkuc3Rfc2l6ZQogICAgICAgIGFzc2VydCBzaXplID09IEFSQ0hJVkVfQllURVMsIGYiYXJjaGl2ZSBpcyB7c2l6ZX0g"
        "Ynl0ZXMsIGV4cGVjdGVkIHtBUkNISVZFX0JZVEVTfSIKICAgICAgICB0MCA9IHRpbWUudGltZSgpCiAgICAgICAgc2hhID0g"
        "ZmlsZV9zaGEyNTYoYXJjaGl2ZSkKICAgICAgICBhc3NlcnQgc2hhID09IEFSQ0hJVkVfU0hBMjU2LCBmImFyY2hpdmUgU0hB"
        "LTI1NiB7c2hhfSAhPSB7QVJDSElWRV9TSEEyNTZ9IgogICAgICAgIHByaW50KGYiW2RhdGFdIHNpemUgYW5kIFNIQS0yNTYg"
        "dmVyaWZpZWQgKHt0aW1lLnRpbWUoKSAtIHQwOi4wZn1zKTsgZXh0cmFjdGluZyIpCiAgICAgICAgZHNfZGlyLm1rZGlyKHBh"
        "cmVudHM9VHJ1ZSwgZXhpc3Rfb2s9VHJ1ZSkKICAgICAgICB3aXRoIHRhcmZpbGUub3BlbihhcmNoaXZlLCAicjpneiIpIGFz"
        "IHRhcjogICMgdGhlIGFyY2hpdmUgaXMgZmxhdDogLi90cmFpbiwgLi9tZXRhZGF0YS5jc3YKICAgICAgICAgICAgdHJ5Ogog"
        "ICAgICAgICAgICAgICAgdGFyLmV4dHJhY3RhbGwoZHNfZGlyLCBmaWx0ZXI9ImRhdGEiKQogICAgICAgICAgICBleGNlcHQg"
        "VHlwZUVycm9yOiAgIyBQeXRob24gd2l0aG91dCB0YXJmaWxlIGV4dHJhY3Rpb24gZmlsdGVycwogICAgICAgICAgICAgICAg"
        "dGFyLmV4dHJhY3RhbGwoZHNfZGlyKQogICAgICAgIGlmIG5vdCBrZWVwX2FyY2hpdmU6CiAgICAgICAgICAgIGFyY2hpdmUu"
        "dW5saW5rKCkKICAgIG1kNSA9IGZpbGVfbWQ1KGRzX2RpciAvICJtZXRhZGF0YS5jc3YiKQogICAgaWYgRkFLRV9EQVRBOgog"
        "ICAgICAgIHByaW50KCJbZGF0YV0gQ1JPUENMSVBfQUxMT1dfRkFLRV9EQVRBPTE6IHNraXBwaW5nIGRhdGFzZXQgY2hlY2tz"
        "IChsb2NhbCB0ZXN0cyBvbmx5KSIpCiAgICAgICAgcmV0dXJuIGRzX2RpcgogICAgYXNzZXJ0IG1kNSA9PSBNRVRBREFUQV9N"
        "RDUsIGYibWV0YWRhdGEuY3N2IE1ENSB7bWQ1fSAhPSB7TUVUQURBVEFfTUQ1fSAoZGlmZmVyZW50IGRhdGFzZXQ/KSIKICAg"
        "IHNpemVzID0gcGQucmVhZF9jc3YoZHNfZGlyIC8gIm1ldGFkYXRhLmNzdiIsIHVzZWNvbHM9WyJzcGxpdCJdKVsic3BsaXQi"
        "XS52YWx1ZV9jb3VudHMoKQogICAgYXNzZXJ0IHNpemVzLnRvX2RpY3QoKSA9PSBFWFBFQ1RFRF9TUExJVF9TSVpFUywgZiJ1"
        "bmV4cGVjdGVkIHNwbGl0IHNpemVzIHtzaXplcy50b19kaWN0KCl9IgogICAgc2FtcGxlID0gcGQucmVhZF9jc3YoZHNfZGly"
        "IC8gIm1ldGFkYXRhLmNzdiIsIHVzZWNvbHM9WyJmaWxlbmFtZSJdKS5zYW1wbGUoMjAwLCByYW5kb21fc3RhdGU9MCkKICAg"
        "IGZyb20gUElMIGltcG9ydCBJbWFnZQoKICAgIGZvciBuYW1lIGluIHNhbXBsZVsiZmlsZW5hbWUiXToKICAgICAgICB3aXRo"
        "IEltYWdlLm9wZW4oaW1hZ2VfcGF0aChkc19kaXIsIG5hbWUpKSBhcyBpbWc6CiAgICAgICAgICAgIGltZy52ZXJpZnkoKQog"
        "ICAgbWFya2VyLndyaXRlX3RleHQoCiAgICAgICAganNvbi5kdW1wcygKICAgICAgICAgICAgewogICAgICAgICAgICAgICAg"
        "Im1pcnJvciI6IE1JUlJPUl9SRVBPLAogICAgICAgICAgICAgICAgInJldmlzaW9uIjogTUlSUk9SX1JFVklTSU9OLAogICAg"
        "ICAgICAgICAgICAgIm1ldGFkYXRhX21kNSI6IG1kNSwKICAgICAgICAgICAgICAgICJzcGxpdF9zaXplcyI6IEVYUEVDVEVE"
        "X1NQTElUX1NJWkVTLAogICAgICAgICAgICAgICAgInZlcmlmaWVkX2F0IjogdGltZS5zdHJmdGltZSgiJVktJW0tJWQgJUg6"
        "JU06JVMiKSwKICAgICAgICAgICAgfSwKICAgICAgICAgICAgaW5kZW50PTIsCiAgICAgICAgKQogICAgKQogICAgcHJpbnQo"
        "ZiJbZGF0YV0gdmVyaWZpZWQge2RzX2Rpcn0iKQogICAgcmV0dXJuIGRzX2RpcgoKCiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSAIG1ldGFk"
        "YXRhICsgcHJvdG9jb2wg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACgoKZGVmIGxvYWRfbWV0YWRhdGEoZHNfZGlyOiBQYXRoKSAtPiB0dXBs"
        "ZVtwZC5EYXRhRnJhbWUsIGxpc3Rbc3RyXV06CiAgICAiIiJSZWFkIG1ldGFkYXRhLmNzdiBhbmQgY2F0ZWdvcmllcy5jc3Y7"
        "IGFkZCBmcmllbmRseSBjb2x1bW5zLgoKICAgIEFkZGVkIGNvbHVtbnM6IGNhbWVyYSAoPSBsb2NhdGlvbl9yZW1hcHBlZCks"
        "IGJ1cnN0ICg9IHNlcXVlbmNlX3JlbWFwcGVkKSwgd2hlbiAoZGF0ZXRpbWUpLAogICAgaG91ciwgaXNfZW1wdHksIGNsYXNz"
        "X25hbWUuIFJldHVybnMgKG1ldGEsIGNsYXNzX25hbWVzKSB3aXRoIGxlbihjbGFzc19uYW1lcykgPT0gMTgyLgogICAgIiIi"
        "CiAgICBkc19kaXIgPSBQYXRoKGRzX2RpcikKICAgIG1ldGEgPSBwZC5yZWFkX2Nzdihkc19kaXIgLyAibWV0YWRhdGEuY3N2"
        "IikKICAgIGNhdHMgPSBwZC5yZWFkX2Nzdihkc19kaXIgLyAiY2F0ZWdvcmllcy5jc3YiKQogICAgY2F0cyA9IGNhdHNbY2F0"
        "c1sieSJdLmJldHdlZW4oMCwgTl9DTEFTU0VTIC0gMSldLnNvcnRfdmFsdWVzKCJ5IikKICAgIGFzc2VydCBjYXRzWyJ5Il0u"
        "dG9saXN0KCkgPT0gbGlzdChyYW5nZShOX0NMQVNTRVMpKSwgImNsYXNzIG1hcCBtdXN0IGNvdmVyIHkgPSAwLi4xODEgb25j"
        "ZSIKICAgIG5hbWVfY29sID0gImVuZ2xpc2giIGlmICJlbmdsaXNoIiBpbiBjYXRzLmNvbHVtbnMgZWxzZSAibmFtZSIKICAg"
        "IG5hbWVzID0gWwogICAgICAgIChzdHIoZSkgaWYgaXNpbnN0YW5jZShlLCBzdHIpIGFuZCBlLnN0cmlwKCkgZWxzZSBzdHIo"
        "bikpCiAgICAgICAgZm9yIGUsIG4gaW4gemlwKGNhdHNbbmFtZV9jb2xdLCBjYXRzWyJuYW1lIl0pCiAgICBdCiAgICBhc3Nl"
        "cnQgbmFtZXNbRU1QVFlfWV0uc3RyaXAoKS5sb3dlcigpID09ICJlbXB0eSIsIGYiZXhwZWN0ZWQgeT0wIHRvIGJlIGVtcHR5"
        "LCBnb3Qge25hbWVzWzBdfSIKCiAgICBtZXRhWyJjYW1lcmEiXSA9IG1ldGFbImxvY2F0aW9uX3JlbWFwcGVkIl0uYXN0eXBl"
        "KGludCkKICAgIG1ldGFbImJ1cnN0Il0gPSBtZXRhWyJzZXF1ZW5jZV9yZW1hcHBlZCJdLmFzdHlwZShpbnQpCiAgICBtZXRh"
        "WyJ3aGVuIl0gPSBwZC50b19kYXRldGltZShtZXRhWyJkYXRldGltZSJdLCBmb3JtYXQ9IiVZLSVtLSVkICVIOiVNOiVTLiVm"
        "IiwgZXJyb3JzPSJjb2VyY2UiKQogICAgbWV0YVsiaG91ciJdID0gbWV0YVsid2hlbiJdLmR0LmhvdXIKICAgIG1ldGFbImlz"
        "X2VtcHR5Il0gPSBtZXRhWyJ5Il0gPT0gRU1QVFlfWQogICAgbWV0YVsiY2xhc3NfbmFtZSJdID0gW25hbWVzW3ldIGZvciB5"
        "IGluIG1ldGFbInkiXV0KICAgIHJldHVybiBtZXRhLCBuYW1lcwoKCmRlZiB2ZXJpZnlfcHJvdG9jb2wobWV0YTogcGQuRGF0"
        "YUZyYW1lKSAtPiBkaWN0OgogICAgIiIiQXNzZXJ0IHRoZSBXSUxEUyBwcm90b2NvbCBmYWN0cyBvdXIgZXhwZXJpbWVudHMg"
        "cmVseSBvbjsgcmV0dXJuIHRoZW0gYXMgYSBkaWN0LiIiIgogICAgc2l6ZXMgPSBtZXRhWyJzcGxpdCJdLnZhbHVlX2NvdW50"
        "cygpLnRvX2RpY3QoKQogICAgYXNzZXJ0IG1ldGFbInkiXS5iZXR3ZWVuKDAsIE5fQ0xBU1NFUyAtIDEpLmFsbCgpLCAibGFi"
        "ZWxzIG91dHNpZGUgMC4uMTgxIgogICAgY2FtcyA9IHtzOiBzZXQobWV0YS5sb2NbbWV0YVsic3BsaXQiXSA9PSBzLCAiY2Ft"
        "ZXJhIl0pIGZvciBzIGluIFNQTElUU30KICAgIGNvdW50cyA9IHtzOiBsZW4oY2Ftc1tzXSkgZm9yIHMgaW4gT09EX1NQTElU"
        "U30KICAgIGlmIG5vdCBGQUtFX0RBVEE6CiAgICAgICAgYXNzZXJ0IHNpemVzID09IEVYUEVDVEVEX1NQTElUX1NJWkVTLCBm"
        "InNwbGl0IHNpemVzIHtzaXplc30iCiAgICAgICAgYXNzZXJ0IG1ldGFbInkiXS5udW5pcXVlKCkgPT0gTl9DTEFTU0VTLCAi"
        "bm90IGFsbCAxODIgY2xhc3NlcyBwcmVzZW50IgogICAgICAgIGFzc2VydCBjb3VudHMgPT0gRVhQRUNURURfQ0FNRVJBUywg"
        "ZiJjYW1lcmEgY291bnRzIHtjb3VudHN9IgogICAgZm9yIGEsIGIgaW4gKCgidHJhaW4iLCAidmFsIiksICgidHJhaW4iLCAi"
        "dGVzdCIpLCAoInZhbCIsICJ0ZXN0IikpOgogICAgICAgIGFzc2VydCBub3QgKGNhbXNbYV0gJiBjYW1zW2JdKSwgZiJjYW1l"
        "cmEgbGVha2FnZSBiZXR3ZWVuIHthfSBhbmQge2J9IgogICAgZm9yIHMgaW4gKCJpZF92YWwiLCAiaWRfdGVzdCIpOgogICAg"
        "ICAgIGFzc2VydCBjYW1zW3NdIDw9IGNhbXNbInRyYWluIl0sIGYie3N9IHNob3VsZCByZXVzZSB0cmFpbmluZyBjYW1lcmFz"
        "IgogICAgYXNzZXJ0IG1ldGFbImZpbGVuYW1lIl0uaXNfdW5pcXVlLCAiZHVwbGljYXRlIGZpbGVuYW1lcyIKICAgIHJldHVy"
        "biB7InNwbGl0X3NpemVzIjogc2l6ZXMsICJvb2RfY2FtZXJhX2NvdW50cyI6IGNvdW50cywgIm5fY2xhc3NlcyI6IE5fQ0xB"
        "U1NFU30KCgpkZWYgc3BsaXRfb3ZlcnZpZXcobWV0YTogcGQuRGF0YUZyYW1lKSAtPiBwZC5EYXRhRnJhbWU6CiAgICAiIiJP"
        "bmUgcm93IHBlciBzcGxpdDogcGhvdG9zLCBjYW1lcmFzLCBidXJzdHMsIGNsYXNzZXMsICUgZW1wdHksICUgaW5mcmFyZWQg"
        "KGlmIGtub3duKS4iIiIKICAgIHJvd3MgPSBbXQogICAgZm9yIHMgaW4gU1BMSVRTOgogICAgICAgIHBhcnQgPSBtZXRhW21l"
        "dGFbInNwbGl0Il0gPT0gc10KICAgICAgICByb3cgPSB7CiAgICAgICAgICAgICJzcGxpdCI6IFNQTElUX0xBQkVMU1tzXSwK"
        "ICAgICAgICAgICAgInBob3RvcyI6IGxlbihwYXJ0KSwKICAgICAgICAgICAgImNhbWVyYXMiOiBwYXJ0WyJjYW1lcmEiXS5u"
        "dW5pcXVlKCksCiAgICAgICAgICAgICJidXJzdHMiOiBwYXJ0WyJidXJzdCJdLm51bmlxdWUoKSwKICAgICAgICAgICAgImNs"
        "YXNzZXMiOiBwYXJ0WyJ5Il0ubnVuaXF1ZSgpLAogICAgICAgICAgICAiJSBlbXB0eSI6IHJvdW5kKDEwMCAqIHBhcnRbImlz"
        "X2VtcHR5Il0ubWVhbigpLCAxKSwKICAgICAgICB9CiAgICAgICAgaWYgImlyIiBpbiBwYXJ0LmNvbHVtbnM6CiAgICAgICAg"
        "ICAgIHJvd1siJSBpbmZyYXJlZCJdID0gcm91bmQoMTAwICogcGFydFsiaXIiXS5tZWFuKCksIDEpCiAgICAgICAgcm93WyJm"
        "aXJzdCBkYXRlIl0gPSBzdHIocGFydFsid2hlbiJdLm1pbigpKVs6MTBdCiAgICAgICAgcm93WyJsYXN0IGRhdGUiXSA9IHN0"
        "cihwYXJ0WyJ3aGVuIl0ubWF4KCkpWzoxMF0KICAgICAgICByb3dzLmFwcGVuZChyb3cpCiAgICByZXR1cm4gcGQuRGF0YUZy"
        "YW1lKHJvd3MpCgoKZGVmIHNwZWNpZXNfY2FtZXJhX3RhYmxlKG1ldGE6IHBkLkRhdGFGcmFtZSwgbmFtZXM6IGxpc3Rbc3Ry"
        "XSkgLT4gcGQuRGF0YUZyYW1lOgogICAgIiIiUGVyIGNsYXNzOiB0cmFpbmluZyBpbWFnZXMsIHRyYWluaW5nIGNhbWVyYXMs"
        "IGFuZCBjb3VudHMgaW4gZWFjaCBldmFsdWF0aW9uIHNwbGl0LiIiIgogICAgdHIgPSBtZXRhW21ldGFbInNwbGl0Il0gPT0g"
        "InRyYWluIl0KICAgIG91dCA9IHBkLkRhdGFGcmFtZSh7InkiOiByYW5nZShOX0NMQVNTRVMpLCAiY2xhc3NfbmFtZSI6IG5h"
        "bWVzfSkKICAgIG91dFsidHJhaW5faW1hZ2VzIl0gPSB0clsieSJdLnZhbHVlX2NvdW50cygpLnJlaW5kZXgob3V0WyJ5Il0s"
        "IGZpbGxfdmFsdWU9MCkudG9fbnVtcHkoKQogICAgb3V0WyJ0cmFpbl9jYW1lcmFzIl0gPSAoCiAgICAgICAgdHIuZ3JvdXBi"
        "eSgieSIpWyJjYW1lcmEiXS5udW5pcXVlKCkucmVpbmRleChvdXRbInkiXSwgZmlsbF92YWx1ZT0wKS50b19udW1weSgpCiAg"
        "ICApCiAgICBmb3IgcyBpbiAoImlkX3ZhbCIsICJ2YWwiLCAiaWRfdGVzdCIsICJ0ZXN0Iik6CiAgICAgICAgY291bnRzID0g"
        "bWV0YS5sb2NbbWV0YVsic3BsaXQiXSA9PSBzLCAieSJdLnZhbHVlX2NvdW50cygpCiAgICAgICAgb3V0W2Yie3N9X2ltYWdl"
        "cyJdID0gY291bnRzLnJlaW5kZXgob3V0WyJ5Il0sIGZpbGxfdmFsdWU9MCkudG9fbnVtcHkoKQogICAgcmV0dXJuIG91dAoK"
        "CiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSAIHBlci1pbWFnZSBzdGF0aXN0aWNzIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
        "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgAoKCmRlZiBvbmVfaW1hZ2Vf"
        "c3RhdHMocGF0aDogc3RyKSAtPiBkaWN0OgogICAgIiIiU2l6ZSwgYnJpZ2h0bmVzcywgY29sb3VyZnVsbmVzcyBhbmQgYW4g"
        "aW5mcmFyZWQgZmxhZywgcmVhZCBhdCAxLzggc2NhbGUgKGZhc3QgSlBFRyBkcmFmdCkuIiIiCiAgICBmcm9tIFBJTCBpbXBv"
        "cnQgSW1hZ2UKCiAgICB0cnk6CiAgICAgICAgd2l0aCBJbWFnZS5vcGVuKHBhdGgpIGFzIGltZzoKICAgICAgICAgICAgd2lk"
        "dGgsIGhlaWdodCA9IGltZy5zaXplCiAgICAgICAgICAgIGltZy5kcmFmdCgiUkdCIiwgKG1heCgxLCB3aWR0aCAvLyA4KSwg"
        "bWF4KDEsIGhlaWdodCAvLyA4KSkpCiAgICAgICAgICAgIGFyciA9IG5wLmFzYXJyYXkoaW1nLmNvbnZlcnQoIlJHQiIpLCBk"
        "dHlwZT1ucC5mbG9hdDMyKQogICAgICAgIGNvbG91cmZ1bG5lc3MgPSBmbG9hdCgoYXJyLm1heChheGlzPTIpIC0gYXJyLm1p"
        "bihheGlzPTIpKS5tZWFuKCkpCiAgICAgICAgcmV0dXJuIHsKICAgICAgICAgICAgIndpZHRoIjogd2lkdGgsCiAgICAgICAg"
        "ICAgICJoZWlnaHQiOiBoZWlnaHQsCiAgICAgICAgICAgICJicmlnaHRuZXNzIjogZmxvYXQoYXJyLm1lYW4oKSksCiAgICAg"
        "ICAgICAgICJjb2xvdXJmdWxuZXNzIjogY29sb3VyZnVsbmVzcywKICAgICAgICAgICAgImlyIjogY29sb3VyZnVsbmVzcyA8"
        "PSBJUl9DT0xPVVJGVUxORVNTX01BWCwKICAgICAgICAgICAgInJlYWRhYmxlIjogVHJ1ZSwKICAgICAgICB9CiAgICBleGNl"
        "cHQgRXhjZXB0aW9uOiAgIyB1bnJlYWRhYmxlIGZpbGU6IGtlZXAgdGhlIHJvdywgZmxhZyBpdAogICAgICAgIHJldHVybiB7"
        "CiAgICAgICAgICAgICJ3aWR0aCI6IC0xLAogICAgICAgICAgICAiaGVpZ2h0IjogLTEsCiAgICAgICAgICAgICJicmlnaHRu"
        "ZXNzIjogbnAubmFuLAogICAgICAgICAgICAiY29sb3VyZnVsbmVzcyI6IG5wLm5hbiwKICAgICAgICAgICAgImlyIjogRmFs"
        "c2UsCiAgICAgICAgICAgICJyZWFkYWJsZSI6IEZhbHNlLAogICAgICAgIH0KCgpkZWYgY29tcHV0ZV9pbWFnZV9zdGF0cygK"
        "ICAgIHBhdGhzOiBsaXN0W3N0cl0sIHdvcmtlcnM6IGludCA9IDgsIGRlc2M6IHN0ciA9ICJpbWFnZSBzdGF0cyIKKSAtPiBw"
        "ZC5EYXRhRnJhbWU6CiAgICAiIiJSdW4gb25lX2ltYWdlX3N0YXRzIG92ZXIgbWFueSBmaWxlcyB3aXRoIGEgcHJvY2VzcyBw"
        "b29sOyByb3dzIGtlZXAgdGhlIGlucHV0IG9yZGVyLiIiIgogICAgZnJvbSBtdWx0aXByb2Nlc3NpbmcgaW1wb3J0IFBvb2wK"
        "CiAgICBmcm9tIHRxZG0uYXV0byBpbXBvcnQgdHFkbQoKICAgIHBhdGhzID0gW3N0cihwKSBmb3IgcCBpbiBwYXRoc10KICAg"
        "IGlmIHdvcmtlcnMgPD0gMToKICAgICAgICByb3dzID0gW29uZV9pbWFnZV9zdGF0cyhwKSBmb3IgcCBpbiB0cWRtKHBhdGhz"
        "LCBkZXNjPWRlc2MsIG1pbmludGVydmFsPTUpXQogICAgZWxzZToKICAgICAgICB3aXRoIFBvb2wod29ya2VycykgYXMgcG9v"
        "bDoKICAgICAgICAgICAgcm93cyA9IGxpc3QoCiAgICAgICAgICAgICAgICB0cWRtKAogICAgICAgICAgICAgICAgICAgIHBv"
        "b2wuaW1hcChvbmVfaW1hZ2Vfc3RhdHMsIHBhdGhzLCBjaHVua3NpemU9NjQpLAogICAgICAgICAgICAgICAgICAgIHRvdGFs"
        "PWxlbihwYXRocyksCiAgICAgICAgICAgICAgICAgICAgZGVzYz1kZXNjLAogICAgICAgICAgICAgICAgICAgIG1pbmludGVy"
        "dmFsPTUsCiAgICAgICAgICAgICAgICApCiAgICAgICAgICAgICkKICAgIHJldHVybiBwZC5EYXRhRnJhbWUocm93cykKCgoj"
        "IOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
        "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgCBtZXRyaWNzIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
        "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
        "gOKUgAoKCmRlZiBtYWNyb19mMSh5X3RydWUsIHlfcHJlZCkgLT4gZmxvYXQ6CiAgICAiIiJXSUxEUyBpV2lsZENhbSBtYWNy"
        "byBGMTogcGVyLWNsYXNzIEYxIGF2ZXJhZ2VkIG92ZXIgdGhlIGNsYXNzZXMgcHJlc2VudCBpbiB5X3RydWUuCgogICAgU2Ft"
        "ZSBhcyBza2xlYXJuLmYxX3Njb3JlKHlfdHJ1ZSwgeV9wcmVkLCBhdmVyYWdlPSdtYWNybycsIGxhYmVscz11bmlxdWUoeV90"
        "cnVlKSksIHdoaWNoIGlzCiAgICB3aGF0IHRoZSBvZmZpY2lhbCBXSUxEUyBldmFsdWF0b3IgY2FsbHMuIENsYXNzZXMgd2l0"
        "aCBubyB0cnVlIGFuZCBubyBwcmVkaWN0ZWQgc3VwcG9ydCBnaXZlIDAuCiAgICAiIiIKICAgIHlfdHJ1ZSA9IG5wLmFzYXJy"
        "YXkoeV90cnVlKS5hc3R5cGUoaW50KQogICAgeV9wcmVkID0gbnAuYXNhcnJheSh5X3ByZWQpLmFzdHlwZShpbnQpCiAgICBs"
        "YWJlbHMgPSBucC51bmlxdWUoeV90cnVlKQogICAgc2l6ZSA9IGludChtYXgoeV90cnVlLm1heCgpLCB5X3ByZWQubWF4KCkp"
        "KSArIDEKICAgIHRwID0gbnAuYmluY291bnQoeV90cnVlW3lfdHJ1ZSA9PSB5X3ByZWRdLCBtaW5sZW5ndGg9c2l6ZSlbbGFi"
        "ZWxzXQogICAgcHJlZF9jb3VudCA9IG5wLmJpbmNvdW50KHlfcHJlZCwgbWlubGVuZ3RoPXNpemUpW2xhYmVsc10KICAgIHRy"
        "dWVfY291bnQgPSBucC5iaW5jb3VudCh5X3RydWUsIG1pbmxlbmd0aD1zaXplKVtsYWJlbHNdCiAgICBkZW5vbSA9IHByZWRf"
        "Y291bnQgKyB0cnVlX2NvdW50ICAjID0gMnRwICsgZnAgKyBmbgogICAgZjEgPSBucC53aGVyZShkZW5vbSA+IDAsIDIgKiB0"
        "cCAvIG5wLm1heGltdW0oZGVub20sIDEpLCAwLjApCiAgICByZXR1cm4gZmxvYXQoZjEubWVhbigpKQoKCmRlZiBhY2N1cmFj"
        "eSh5X3RydWUsIHlfcHJlZCkgLT4gZmxvYXQ6CiAgICByZXR1cm4gZmxvYXQoKG5wLmFzYXJyYXkoeV90cnVlKSA9PSBucC5h"
        "c2FycmF5KHlfcHJlZCkpLm1lYW4oKSkKCgojIOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKU"
        "gOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgOKUgCBNZWdhRGV0ZWN0b3Ig4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACgoKZGVmIGNodW5rX3JhbmdlcyhuX2l0ZW1zOiBpbnQsIGNodW5rX3NpemU6IGlu"
        "dCwgc2hhcmQ6IGludCA9IDAsIG5fc2hhcmRzOiBpbnQgPSAxKSAtPiBsaXN0W3R1cGxlXToKICAgICIiIlNwbGl0IFswLCBu"
        "X2l0ZW1zKSBpbnRvIG51bWJlcmVkIGNodW5rczsgYSBzaGFyZCB0YWtlcyBldmVyeSBuX3NoYXJkcy10aCBjaHVuay4KCiAg"
        "ICBSZXR1cm5zIFsoY2h1bmtfaWQsIHN0YXJ0LCBzdG9wKSwgLi4uXS4gQ2h1bmsgaWRzIGFyZSBnbG9iYWwsIHNvIHNoYXJk"
        "cyBuZXZlciBvdmVybGFwIGFuZAogICAgbWVyZ2luZyBpcyBhIGNvbmNhdCBvZiBhbGwgY2h1bmsgZmlsZXMuCiAgICAiIiIK"
        "ICAgIGFzc2VydCAwIDw9IHNoYXJkIDwgbl9zaGFyZHMsIGYic2hhcmQge3NoYXJkfSBub3QgaW4gWzAsIHtuX3NoYXJkc30p"
        "IgogICAgY2h1bmtzID0gWwogICAgICAgIChpLCBzdGFydCwgbWluKHN0YXJ0ICsgY2h1bmtfc2l6ZSwgbl9pdGVtcykpCiAg"
        "ICAgICAgZm9yIGksIHN0YXJ0IGluIGVudW1lcmF0ZShyYW5nZSgwLCBuX2l0ZW1zLCBjaHVua19zaXplKSkKICAgIF0KICAg"
        "IHJldHVybiBbYyBmb3IgYyBpbiBjaHVua3MgaWYgY1swXSAlIG5fc2hhcmRzID09IHNoYXJkXQoKCmRlZiBwYXJzZV9zaGFy"
        "ZCh0ZXh0OiBzdHIgfCBOb25lKSAtPiB0dXBsZVtpbnQsIGludF06CiAgICAiIiInMS8zJyAtPiAoMSwgMyk7IGVtcHR5IC0+"
        "ICgwLCAxKS4gU2hhcmRzIGFyZSAwLWJhc2VkLiIiIgogICAgaWYgbm90IHRleHQ6CiAgICAgICAgcmV0dXJuIDAsIDEKICAg"
        "IHNoYXJkLCBuX3NoYXJkcyA9IChpbnQoeCkgZm9yIHggaW4gc3RyKHRleHQpLnNwbGl0KCIvIikpCiAgICByZXR1cm4gc2hh"
        "cmQsIG5fc2hhcmRzCgoKZGVmIGRvd25sb2FkX21kX3dlaWdodHMoZGVzdF9kaXI6IFBhdGgpIC0+IHR1cGxlW1BhdGgsIGRp"
        "Y3RdOgogICAgIiIiRG93bmxvYWQgTWVnYURldGVjdG9yIHY1YSBmcm9tIHRoZSBvZmZpY2lhbCByZWxlYXNlIChvbmNlKSBh"
        "bmQgdmVyaWZ5IGl0cyBNRDUuCgogICAgUmV0dXJucyAocGF0aCwgaW5mbykgd2hlcmUgaW5mbyByZWNvcmRzIHVybCwgbWQ1"
        "IGFuZCBzaGEyNTYgZm9yIHRoZSBwYXBlciAvIFcmQiBjb25maWcuCiAgICAiIiIKICAgIGltcG9ydCB1cmxsaWIucmVxdWVz"
        "dAoKICAgIGRlc3RfZGlyID0gUGF0aChkZXN0X2RpcikKICAgIGRlc3RfZGlyLm1rZGlyKHBhcmVudHM9VHJ1ZSwgZXhpc3Rf"
        "b2s9VHJ1ZSkKICAgIHBhdGggPSBkZXN0X2RpciAvIFBhdGgoTURfV0VJR0hUU19VUkwpLm5hbWUKICAgIGlmIG5vdCBwYXRo"
        "LmlzX2ZpbGUoKSBvciBmaWxlX21kNShwYXRoKSAhPSBNRF9XRUlHSFRTX01ENToKICAgICAgICBwcmludChmIlttZF0gZG93"
        "bmxvYWRpbmcge01EX1dFSUdIVFNfVVJMfSIpCiAgICAgICAgdG1wID0gcGF0aC53aXRoX3N1ZmZpeCgiLnBhcnQiKQogICAg"
        "ICAgIHVybGxpYi5yZXF1ZXN0LnVybHJldHJpZXZlKE1EX1dFSUdIVFNfVVJMLCB0bXApCiAgICAgICAgdG1wLnJlbmFtZShw"
        "YXRoKQogICAgbWQ1ID0gZmlsZV9tZDUocGF0aCkKICAgIGFzc2VydCBtZDUgPT0gTURfV0VJR0hUU19NRDUsIGYiTWVnYURl"
        "dGVjdG9yIHdlaWdodHMgTUQ1IHttZDV9ICE9IHtNRF9XRUlHSFRTX01ENX0iCiAgICByZXR1cm4gcGF0aCwgewogICAgICAg"
        "ICJtZF92ZXJzaW9uIjogTURfVkVSU0lPTiwKICAgICAgICAibWRfd2VpZ2h0c191cmwiOiBNRF9XRUlHSFRTX1VSTCwKICAg"
        "ICAgICAibWRfd2VpZ2h0c19tZDUiOiBtZDUsCiAgICAgICAgIm1kX3dlaWdodHNfc2hhMjU2IjogZmlsZV9zaGEyNTYocGF0"
        "aCksCiAgICAgICAgIm1kX2ltYWdlX3NpemUiOiBNRF9JTUFHRV9TSVpFLAogICAgICAgICJtZF9jb25mX2Zsb29yIjogTURf"
        "Q09ORl9GTE9PUiwKICAgIH0KCgpkZWYgX2xvYWRfZm9yX21kKHBhdGg6IHN0cik6CiAgICBmcm9tIG1lZ2FkZXRlY3Rvci52"
        "aXN1YWxpemF0aW9uIGltcG9ydCB2aXN1YWxpemF0aW9uX3V0aWxzIGFzIHZpc191dGlscwoKICAgIHRyeToKICAgICAgICBy"
        "ZXR1cm4gdmlzX3V0aWxzLmxvYWRfaW1hZ2UocGF0aCkgICMgaGFuZGxlcyBFWElGIHJvdGF0aW9uLCByZXR1cm5zIFJHQiBQ"
        "SUwgaW1hZ2UKICAgIGV4Y2VwdCBFeGNlcHRpb24gYXMgZXJyOiAgIyBrZWVwIGdvaW5nOyB0aGUgcm93IHJlY29yZHMgdGhl"
        "IGZhaWx1cmUKICAgICAgICByZXR1cm4gZXJyCgoKZGVmIHJ1bl9tZF9iYXRjaGVzKAogICAgZGV0ZWN0b3IsCiAgICBwYXRo"
        "czogbGlzdCwKICAgIGJhdGNoX3NpemU6IGludCA9IDE2LAogICAgdGhyZWFkczogaW50ID0gOCwKICAgIGNvbmZfZmxvb3I6"
        "IGZsb2F0ID0gTURfQ09ORl9GTE9PUiwKICAgIGltYWdlX3NpemU6IGludCA9IE1EX0lNQUdFX1NJWkUsCikgLT4gbGlzdFtk"
        "aWN0XToKICAgICIiIlJ1biBNZWdhRGV0ZWN0b3Igb3ZlciBpbWFnZSBmaWxlcyBpbiBiYXRjaGVzOyBvbmUgcmVzdWx0IGRp"
        "Y3QgcGVyIHBhdGgsIHNhbWUgb3JkZXIuCgogICAgSW1hZ2VzIGFyZSBkZWNvZGVkIGJ5IGEgdGhyZWFkIHBvb2wgd2hpbGUg"
        "dGhlIEdQVSB3b3Jrcy4gQSBmaWxlIHRoYXQgY2Fubm90IGJlIHJlYWQgZ2V0cwogICAgeydmYWlsdXJlJzogJ2ltYWdlIGxv"
        "YWQ6IC4uLid9IGluc3RlYWQgb2YgZGV0ZWN0aW9ucy4KICAgICIiIgogICAgZnJvbSBjb25jdXJyZW50LmZ1dHVyZXMgaW1w"
        "b3J0IFRocmVhZFBvb2xFeGVjdXRvcgoKICAgIHBhdGhzID0gW3N0cihwKSBmb3IgcCBpbiBwYXRoc10KICAgIHJlc3VsdHM6"
        "IGxpc3RbZGljdF0gPSBbXQogICAgd2l0aCBUaHJlYWRQb29sRXhlY3V0b3IobWF4X3dvcmtlcnM9dGhyZWFkcykgYXMgcG9v"
        "bDoKICAgICAgICBpbWFnZXMgPSBwb29sLm1hcChfbG9hZF9mb3JfbWQsIHBhdGhzKQogICAgICAgIGJhdGNoX2ltZ3MsIGJh"
        "dGNoX2lkcyA9IFtdLCBbXQoKICAgICAgICBkZWYgZmx1c2goKToKICAgICAgICAgICAgaWYgbm90IGJhdGNoX2ltZ3M6CiAg"
        "ICAgICAgICAgICAgICByZXR1cm4KICAgICAgICAgICAgb3V0ID0gZGV0ZWN0b3IuZ2VuZXJhdGVfZGV0ZWN0aW9uc19vbmVf"
        "YmF0Y2goCiAgICAgICAgICAgICAgICBsaXN0KGJhdGNoX2ltZ3MpLAogICAgICAgICAgICAgICAgaW1hZ2VfaWQ9bGlzdChi"
        "YXRjaF9pZHMpLAogICAgICAgICAgICAgICAgZGV0ZWN0aW9uX3RocmVzaG9sZD1jb25mX2Zsb29yLAogICAgICAgICAgICAg"
        "ICAgaW1hZ2Vfc2l6ZT1pbWFnZV9zaXplLAogICAgICAgICAgICApCiAgICAgICAgICAgIGdvdCA9IFtzdHIoci5nZXQoImZp"
        "bGUiKSkgZm9yIHIgaW4gb3V0XQogICAgICAgICAgICBhc3NlcnQgZ290ID09IGJhdGNoX2lkcywgIk1lZ2FEZXRlY3RvciBy"
        "ZXR1cm5lZCByZXN1bHRzIG91dCBvZiBvcmRlciIKICAgICAgICAgICAgcmVzdWx0cy5leHRlbmQob3V0KQogICAgICAgICAg"
        "ICBiYXRjaF9pbWdzLmNsZWFyKCkKICAgICAgICAgICAgYmF0Y2hfaWRzLmNsZWFyKCkKCiAgICAgICAgZm9yIHBhdGgsIGlt"
        "ZyBpbiB6aXAocGF0aHMsIGltYWdlcyk6CiAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoaW1nLCBFeGNlcHRpb24pOgogICAg"
        "ICAgICAgICAgICAgZmx1c2goKSAgIyBrZWVwIG91dHB1dCBvcmRlciBhbGlnbmVkIHdpdGggaW5wdXQgb3JkZXIKICAgICAg"
        "ICAgICAgICAgIHJlc3VsdHMuYXBwZW5kKHsiZmlsZSI6IHBhdGgsICJkZXRlY3Rpb25zIjogW10sICJmYWlsdXJlIjogZiJp"
        "bWFnZSBsb2FkOiB7aW1nfSJ9KQogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgYmF0Y2hfaW1ncy5hcHBl"
        "bmQoaW1nKQogICAgICAgICAgICBiYXRjaF9pZHMuYXBwZW5kKHBhdGgpCiAgICAgICAgICAgIGlmIGxlbihiYXRjaF9pbWdz"
        "KSA9PSBiYXRjaF9zaXplOgogICAgICAgICAgICAgICAgZmx1c2goKQogICAgICAgIGZsdXNoKCkKICAgIGFzc2VydCBsZW4o"
        "cmVzdWx0cykgPT0gbGVuKHBhdGhzKSwgZiJ7bGVuKHJlc3VsdHMpfSByZXN1bHRzIGZvciB7bGVuKHBhdGhzKX0gaW1hZ2Vz"
        "IgogICAgcmV0dXJuIHJlc3VsdHMKCgpCT1hfQ09MVU1OUyA9IFsiZmlsZW5hbWUiLCAiZGV0X3JhbmsiLCAiY2F0ZWdvcnki"
        "LCAiY29uZiIsICJ4IiwgInkiLCAidyIsICJoIiwgImZhaWx1cmUiXQoKCmRlZiBkZXRlY3Rpb25fcm93cyhmaWxlbmFtZTog"
        "c3RyLCByZXN1bHQ6IGRpY3QpIC0+IGxpc3RbZGljdF06CiAgICAiIiJGbGF0dGVuIG9uZSBNZWdhRGV0ZWN0b3IgcmVzdWx0"
        "IGludG8gcm93cyAob25lIHBlciBib3gsIHNvcnRlZCBieSBjb25maWRlbmNlKS4KCiAgICBBIHBob3RvIHdpdGggbm8gYm94"
        "ZXMga2VlcHMgb25lIHJvdyB3aXRoIGRldF9yYW5rID0gLTEgc28gZXZlcnkgaW1hZ2UgYXBwZWFycyBpbiB0aGUgdGFibGUu"
        "CiAgICBiYm94ID0gW3hfbWluLCB5X21pbiwgd2lkdGgsIGhlaWdodF0sIG5vcm1hbGlzZWQgdG8gWzAsIDFdIChNZWdhRGV0"
        "ZWN0b3IncyBmb3JtYXQpLgogICAgIiIiCiAgICBmYWlsdXJlID0gcmVzdWx0LmdldCgiZmFpbHVyZSIpIGlmIGlzaW5zdGFu"
        "Y2UocmVzdWx0LCBkaWN0KSBlbHNlICJubyByZXN1bHQiCiAgICBkZXRzID0gc29ydGVkKAogICAgICAgIChyZXN1bHQgb3Ig"
        "e30pLmdldCgiZGV0ZWN0aW9ucyIpIG9yIFtdLCBrZXk9bGFtYmRhIGQ6IGZsb2F0KGRbImNvbmYiXSksIHJldmVyc2U9VHJ1"
        "ZQogICAgKQogICAgaWYgZmFpbHVyZSBvciBub3QgZGV0czoKICAgICAgICByZXR1cm4gWwogICAgICAgICAgICB7CiAgICAg"
        "ICAgICAgICAgICAiZmlsZW5hbWUiOiBmaWxlbmFtZSwKICAgICAgICAgICAgICAgICJkZXRfcmFuayI6IC0xLAogICAgICAg"
        "ICAgICAgICAgImNhdGVnb3J5IjogIiIsCiAgICAgICAgICAgICAgICAiY29uZiI6IG5wLm5hbiwKICAgICAgICAgICAgICAg"
        "ICJ4IjogbnAubmFuLAogICAgICAgICAgICAgICAgInkiOiBucC5uYW4sCiAgICAgICAgICAgICAgICAidyI6IG5wLm5hbiwK"
        "ICAgICAgICAgICAgICAgICJoIjogbnAubmFuLAogICAgICAgICAgICAgICAgImZhaWx1cmUiOiBzdHIoZmFpbHVyZSBvciAi"
        "IiksCiAgICAgICAgICAgIH0KICAgICAgICBdCiAgICByZXR1cm4gWwogICAgICAgIHsKICAgICAgICAgICAgImZpbGVuYW1l"
        "IjogZmlsZW5hbWUsCiAgICAgICAgICAgICJkZXRfcmFuayI6IHJhbmssCiAgICAgICAgICAgICJjYXRlZ29yeSI6IE1EX0NB"
        "VEVHT1JJRVMuZ2V0KHN0cihkWyJjYXRlZ29yeSJdKSwgc3RyKGRbImNhdGVnb3J5Il0pKSwKICAgICAgICAgICAgImNvbmYi"
        "OiBmbG9hdChkWyJjb25mIl0pLAogICAgICAgICAgICAieCI6IGZsb2F0KGRbImJib3giXVswXSksCiAgICAgICAgICAgICJ5"
        "IjogZmxvYXQoZFsiYmJveCJdWzFdKSwKICAgICAgICAgICAgInciOiBmbG9hdChkWyJiYm94Il1bMl0pLAogICAgICAgICAg"
        "ICAiaCI6IGZsb2F0KGRbImJib3giXVszXSksCiAgICAgICAgICAgICJmYWlsdXJlIjogIiIsCiAgICAgICAgfQogICAgICAg"
        "IGZvciByYW5rLCBkIGluIGVudW1lcmF0ZShkZXRzKQogICAgXQoKCmRlZiByZWFkX2JveGVzKHBhdGgpIC0+IHBkLkRhdGFG"
        "cmFtZToKICAgICIiIlJlYWQgYSBib3ggdGFibGUgKGNodW5rIG9yIGJveGVzX2FsbC5jc3YuZ3opIHdpdGggdGV4dCBjb2x1"
        "bW5zIGtlcHQgYXMgdGV4dC4KCiAgICBQaG90b3Mgd2l0aG91dCBib3hlcyBoYXZlIGVtcHR5IHN0cmluZ3MgZm9yIGNhdGVn"
        "b3J5L2ZhaWx1cmUgYW5kIE5hTiBjb29yZGluYXRlcy4KICAgICIiIgogICAgYm94ZXMgPSBwZC5yZWFkX2NzdigKICAgICAg"
        "ICBwYXRoLCBkdHlwZT17ImZpbGVuYW1lIjogc3RyLCAiY2F0ZWdvcnkiOiBzdHIsICJmYWlsdXJlIjogc3RyfSwga2VlcF9k"
        "ZWZhdWx0X25hPUZhbHNlCiAgICApCiAgICBmb3IgY29sIGluICgiY29uZiIsICJ4IiwgInkiLCAidyIsICJoIik6CiAgICAg"
        "ICAgYm94ZXNbY29sXSA9IHBkLnRvX251bWVyaWMoYm94ZXNbY29sXSwgZXJyb3JzPSJjb2VyY2UiKQogICAgcmV0dXJuIGJv"
        "eGVzCgoKZGVmIHBlcl9pbWFnZV9ib3hfc3VtbWFyeSgKICAgIGJveGVzOiBwZC5EYXRhRnJhbWUsIHRocmVzaG9sZHM9KDAu"
        "MSwgMC4yLCAwLjMsIDAuNSwgMC44KQopIC0+IHBkLkRhdGFGcmFtZToKICAgICIiIk9uZSByb3cgcGVyIGltYWdlOiBtYXgg"
        "YW5pbWFsIGNvbmZpZGVuY2UgYW5kIG51bWJlciBvZiBhbmltYWwgYm94ZXMgYWJvdmUgZWFjaCB0aHJlc2hvbGQuIiIiCiAg"
        "ICBhbmltYWxzID0gYm94ZXNbYm94ZXNbImNhdGVnb3J5Il0gPT0gImFuaW1hbCJdCiAgICBvdXQgPSBwZC5EYXRhRnJhbWUo"
        "eyJmaWxlbmFtZSI6IGJveGVzWyJmaWxlbmFtZSJdLnVuaXF1ZSgpfSkKICAgIG1heF9jb25mID0gYW5pbWFscy5ncm91cGJ5"
        "KCJmaWxlbmFtZSIpWyJjb25mIl0ubWF4KCkKICAgIG91dFsibWF4X2FuaW1hbF9jb25mIl0gPSBvdXRbImZpbGVuYW1lIl0u"
        "bWFwKG1heF9jb25mKS5maWxsbmEoMC4wKQogICAgZm9yIHQgaW4gdGhyZXNob2xkczoKICAgICAgICBjb3VudHMgPSBhbmlt"
        "YWxzW2FuaW1hbHNbImNvbmYiXSA+PSB0XS5ncm91cGJ5KCJmaWxlbmFtZSIpLnNpemUoKQogICAgICAgIG91dFtmIm5fYW5p"
        "bWFsQHt0fSJdID0gb3V0WyJmaWxlbmFtZSJdLm1hcChjb3VudHMpLmZpbGxuYSgwKS5hc3R5cGUoaW50KQogICAgZmFpbHVy"
        "ZXMgPSBib3hlcy5sb2NbYm94ZXNbImZhaWx1cmUiXS5maWxsbmEoIiIpICE9ICIiLCAiZmlsZW5hbWUiXS51bmlxdWUoKQog"
        "ICAgb3V0WyJmYWlsdXJlIl0gPSBvdXRbImZpbGVuYW1lIl0uaXNpbihmYWlsdXJlcykKICAgIHJldHVybiBvdXQKCgpkZWYg"
        "c3F1YXJlX2Nyb3BfYm94KGJib3gsIHdpZHRoOiBpbnQsIGhlaWdodDogaW50LCBwYWQ6IGZsb2F0ID0gMC4xKSAtPiB0dXBs"
        "ZVtpbnQsIGludCwgaW50LCBpbnRdOgogICAgIiIiTm9ybWFsaXNlZCBbeCwgeSwgdywgaF0gYm94IC0+IHNxdWFyZSBwaXhl"
        "bCBib3ggKGxlZnQsIHRvcCwgcmlnaHQsIGJvdHRvbSkgd2l0aCBwYWRkaW5nLgoKICAgIFRoZSBzcXVhcmUgc2lkZSBpcyB0"
        "aGUgbG9uZ2VyIGJveCBzaWRlIHRpbWVzICgxICsgMipwYWQpLCBjZW50cmVkIG9uIHRoZSBib3ggYW5kIHNoaWZ0ZWQgKG5v"
        "dAogICAgc3F1YXNoZWQpIHRvIHN0YXkgaW5zaWRlIHRoZSBpbWFnZS4gSWYgdGhlIHNxdWFyZSBpcyBsYXJnZXIgdGhhbiB0"
        "aGUgaW1hZ2UgaW4gYSBkaXJlY3Rpb24sIGl0CiAgICBpcyBjZW50cmVkIHRoZXJlIGFuZCBleHRlbmRzIHBhc3QgdGhlIGVk"
        "Z2U6IFBJTCdzIEltYWdlLmNyb3AgZmlsbHMgdGhhdCBhcmVhIHdpdGggYmxhY2ssIHNvIHRoZQogICAgYW5pbWFsIGlzIG5l"
        "dmVyIGN1dCBvZmYgKGxldHRlcmJveGluZykuCiAgICAiIiIKICAgIHgsIHksIHcsIGggPSAoZmxvYXQodikgZm9yIHYgaW4g"
        "YmJveCkKICAgIGN4LCBjeSA9ICh4ICsgdyAvIDIpICogd2lkdGgsICh5ICsgaCAvIDIpICogaGVpZ2h0CiAgICBzaWRlID0g"
        "bWF4KDIuMCwgbWF4KHcgKiB3aWR0aCwgaCAqIGhlaWdodCkgKiAoMSArIDIgKiBwYWQpKQoKICAgIGRlZiBfc3RhcnQoY2Vu"
        "dHJlOiBmbG9hdCwgc2l6ZTogaW50KSAtPiBmbG9hdDoKICAgICAgICBpZiBzaWRlID49IHNpemU6CiAgICAgICAgICAgIHJl"
        "dHVybiAoc2l6ZSAtIHNpZGUpIC8gMiAgIyBsYXJnZXIgdGhhbiB0aGUgaW1hZ2U6IGNlbnRyZSBpdCwgcGFkIGJvdGggc2lk"
        "ZXMKICAgICAgICByZXR1cm4gbWluKG1heChjZW50cmUgLSBzaWRlIC8gMiwgMC4wKSwgc2l6ZSAtIHNpZGUpCgogICAgbGVm"
        "dCwgdG9wID0gX3N0YXJ0KGN4LCB3aWR0aCksIF9zdGFydChjeSwgaGVpZ2h0KQogICAgcmV0dXJuIChpbnQocm91bmQobGVm"
        "dCkpLCBpbnQocm91bmQodG9wKSksIGludChyb3VuZChsZWZ0ICsgc2lkZSkpLCBpbnQocm91bmQodG9wICsgc2lkZSkpKQoK"
        "CiMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSAIFdlaWdodHMgJiBCaWFzZXMg4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA"
        "4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSA4pSACgoKZGVmIGdp"
        "dF9jb21taXQocmVwb19kaXI6IFBhdGggfCBOb25lID0gTm9uZSkgLT4gc3RyOgogICAgdHJ5OgogICAgICAgIHJldHVybiAo"
        "CiAgICAgICAgICAgIHN1YnByb2Nlc3MuY2hlY2tfb3V0cHV0KAogICAgICAgICAgICAgICAgWyJnaXQiLCAicmV2LXBhcnNl"
        "IiwgIkhFQUQiXSwKICAgICAgICAgICAgICAgIGN3ZD1zdHIocmVwb19kaXIgb3IgUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgp"
        "LnBhcmVudCksCiAgICAgICAgICAgICAgICBzdGRlcnI9c3VicHJvY2Vzcy5ERVZOVUxMLAogICAgICAgICAgICApCiAgICAg"
        "ICAgICAgIC5kZWNvZGUoKQogICAgICAgICAgICAuc3RyaXAoKQogICAgICAgICkKICAgIGV4Y2VwdCBFeGNlcHRpb246CiAg"
        "ICAgICAgcmV0dXJuICJ1bmtub3duIgoKCmRlZiB3YW5kYl9ydW4obmFtZTogc3RyLCBqb2JfdHlwZTogc3RyLCBjb25maWc6"
        "IGRpY3QgfCBOb25lID0gTm9uZSwgZW5hYmxlZDogYm9vbCA9IFRydWUpOgogICAgIiIiU3RhcnQgYSBXJkIgcnVuIGluIHRo"
        "ZSB0ZWFtIHByb2plY3QgKGdyb3VwICdjcm9wLWNsaXAnKTsgcmV0dXJucyBOb25lIHdoZW4gZGlzYWJsZWQuIiIiCiAgICBp"
        "ZiBub3QgZW5hYmxlZDoKICAgICAgICByZXR1cm4gTm9uZQogICAgaW1wb3J0IHdhbmRiCgogICAgb3MuZW52aXJvblsiV0FO"
        "REJfQkFTRV9VUkwiXSA9IFdBTkRCX0JBU0VfVVJMCiAgICBjb25maWcgPSBkaWN0KGNvbmZpZyBvciB7fSkKICAgIGNvbmZp"
        "Zy5zZXRkZWZhdWx0KCJnaXRfY29tbWl0IiwgZ2l0X2NvbW1pdCgpKQogICAgcmV0dXJuIHdhbmRiLmluaXQoCiAgICAgICAg"
        "ZW50aXR5PVdBTkRCX0VOVElUWSwKICAgICAgICBwcm9qZWN0PVdBTkRCX1BST0pFQ1QsCiAgICAgICAgZ3JvdXA9V0FOREJf"
        "R1JPVVAsCiAgICAgICAgbmFtZT1uYW1lLAogICAgICAgIGpvYl90eXBlPWpvYl90eXBlLAogICAgICAgIHRhZ3M9W1dBTkRC"
        "X0dST1VQLCBqb2JfdHlwZV0sCiAgICAgICAgY29uZmlnPWNvbmZpZywKICAgICAgICByZWluaXQ9VHJ1ZSwKICAgICkKCgpk"
        "ZWYgbG9nX2FydGlmYWN0KHJ1biwgbmFtZTogc3RyLCBraW5kOiBzdHIsIHBhdGhzOiBsaXN0W1BhdGhdLCBtZXRhZGF0YTog"
        "ZGljdCB8IE5vbmUgPSBOb25lKToKICAgICIiIlVwbG9hZCBmaWxlcyBhcyBhIHZlcnNpb25lZCBXJkIgYXJ0aWZhY3QgKGUu"
        "Zy4gYm94ZXMsIGltYWdlIHN0YXRzLCBjaGVja3BvaW50cykuIiIiCiAgICBpZiBydW4gaXMgTm9uZToKICAgICAgICBwcmlu"
        "dChmIlt3YW5kYl0gZGlzYWJsZWQ6IG5vdCB1cGxvYWRpbmcgYXJ0aWZhY3Qge25hbWV9IikKICAgICAgICByZXR1cm4gTm9u"
        "ZQogICAgaW1wb3J0IHdhbmRiCgogICAgYXJ0ID0gd2FuZGIuQXJ0aWZhY3QobmFtZSwgdHlwZT1raW5kLCBtZXRhZGF0YT1t"
        "ZXRhZGF0YSBvciB7fSkKICAgIGZvciBwIGluIHBhdGhzOgogICAgICAgIGFydC5hZGRfZmlsZShzdHIocCkpCiAgICBydW4u"
        "bG9nX2FydGlmYWN0KGFydCkKICAgIHByaW50KGYiW3dhbmRiXSBsb2dnZWQgYXJ0aWZhY3Qge25hbWV9ICh7bGVuKHBhdGhz"
        "KX0gZmlsZShzKSkiKQogICAgcmV0dXJuIGFydAoKCmRlZiBmZXRjaF9hcnRpZmFjdChuYW1lOiBzdHIsIGRlc3Q6IFBhdGgs"
        "IGFsaWFzOiBzdHIgPSAibGF0ZXN0IiwgcnVuPU5vbmUpIC0+IFBhdGg6CiAgICAiIiJEb3dubG9hZCBhIHRlYW0gYXJ0aWZh"
        "Y3QgKGUuZy4gJ21lZ2FkZXRlY3Rvci12NWEtYm94ZXMnKSBpbnRvIGRlc3Q7IHJldHVybnMgdGhlIGZvbGRlci4iIiIKICAg"
        "IGltcG9ydCB3YW5kYgoKICAgIG9zLmVudmlyb25bIldBTkRCX0JBU0VfVVJMIl0gPSBXQU5EQl9CQVNFX1VSTAogICAgZnVs"
        "bCA9IGYie1dBTkRCX0VOVElUWX0ve1dBTkRCX1BST0pFQ1R9L3tuYW1lfTp7YWxpYXN9IgogICAgYXJ0ID0gcnVuLnVzZV9h"
        "cnRpZmFjdChmdWxsKSBpZiBydW4gaXMgbm90IE5vbmUgZWxzZSB3YW5kYi5BcGkoKS5hcnRpZmFjdChmdWxsKQogICAgcmV0"
        "dXJuIFBhdGgoYXJ0LmRvd25sb2FkKHJvb3Q9c3RyKGRlc3QpKSkK"
    )
    _dir = Path.home() / "cropclip" / "code"
    _dir.mkdir(parents=True, exist_ok=True)
    (_dir / "cropclip_common.py").write_bytes(_b64.b64decode(_COMMON_B64))
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
    import cropclip_common as cc

    cc = importlib.reload(cc)  # a Marimo re-run picks up a re-embedded module
    cc.WANDB_BASE_URL = WANDB_BASE_URL  # common.py uses it for every run and artifact
    print(f"shared code: {_dir / 'cropclip_common.py'} (from {COMMON_SOURCE['file']} @ {COMMON_SOURCE['commit'][:8]})")
    return COMMON_SOURCE, cc


@app.cell
def _(RUN_NAME, cc, os):
    WORK_DIR = cc.work_root()
    os.environ.setdefault("HF_HOME", str(WORK_DIR / "hf"))  # model weights persist with the data
    INDEX_DIR = WORK_DIR / "crop_index"
    RUN_DIR = WORK_DIR / "runs" / RUN_NAME
    LOGIT_DIR = RUN_DIR / "logits"
    FIG_DIR = WORK_DIR / "figures"
    for _d in (INDEX_DIR, LOGIT_DIR, FIG_DIR, WORK_DIR / "logs"):
        _d.mkdir(parents=True, exist_ok=True)
    print("run dir:", RUN_DIR)
    return FIG_DIR, INDEX_DIR, LOGIT_DIR, RUN_DIR, WORK_DIR


@app.cell
def _(WORK_DIR, importlib, os, subprocess, sys):
    # Packages: install only what is missing (never touches torch / numpy in the kernel env)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before CUDA starts
    _need = {"open_clip": "open_clip_torch", "huggingface_hub": "huggingface_hub", "wandb": "wandb",
             "matplotlib": "matplotlib", "PIL": "pillow", "tqdm": "tqdm"}
    _missing = [_pkg for _mod, _pkg in _need.items() if importlib.util.find_spec(_mod) is None]
    if _missing:
        print("installing:", _missing)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_missing], check=True)

    import matplotlib as _mpl

    _mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import open_clip
    import pandas as pd
    from PIL import Image, ImageDraw
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T
    from tqdm import tqdm

    assert torch.cuda.is_available(), "fine-tuning needs a GPU"
    DEVICE = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("torch", torch.__version__, "| open_clip", open_clip.__version__, "| GPU:",
          torch.cuda.get_device_name(0), "| HF_HOME", os.environ["HF_HOME"], "| work", WORK_DIR)
    return DEVICE, DataLoader, Dataset, Image, ImageDraw, T, nn, np, open_clip, pd, plt, torch, tqdm


@app.cell
def _(Path, RUN_DIR, json, os, time):
    # One process per run per machine: refuse if another live process (e.g. a nohup copy) holds the lock.
    # PIDs get reused (containers restart them from 1), so a lock only counts if the PID *and* its
    # kernel start time still match; otherwise it is a stale lock from a dead process and is taken over.
    def _proc_start(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        except Exception:
            return None

    _lock = RUN_DIR / ".run.lock"
    if _lock.is_file():
        try:
            _held = json.loads(_lock.read_text())
        except Exception:
            _held = {}
        _pid = int(_held.get("pid", -1))
        _alive = (_pid > 0 and _pid != os.getpid() and _held.get("proc_start") is not None
                  and _proc_start(_pid) == _held.get("proc_start"))
        assert not _alive, f"run {RUN_DIR.name} is already being trained by PID {_pid}; stop it or wait"
        if _pid != os.getpid():
            print(f"taking over stale run lock (PID {_pid} is no longer running this run)")
    _lock.write_text(json.dumps({"pid": os.getpid(), "proc_start": _proc_start(os.getpid()),
                                 "host": os.uname().nodename, "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
    RUN_LOCK = _lock
    print(f"run lock held by PID {os.getpid()}")
    return (RUN_LOCK,)


@app.cell
def _(mo):
    mo.md(r"""## 1 · Dataset, crop index (notebook 02) and crop cache""")
    return


@app.cell
def _(WORK_DIR, cc):
    DS_DIR = cc.ensure_dataset()
    meta, CLASS_NAMES = cc.load_metadata(DS_DIR)
    PROTOCOL = cc.verify_protocol(meta)
    print(f"{len(meta):,} images | {len(CLASS_NAMES)} classes | split sizes {PROTOCOL['split_sizes']} "
          f"| dataset {DS_DIR} (work {WORK_DIR})")
    return CLASS_NAMES, DS_DIR, meta


@app.cell
def _(
    BACKBONE,
    BATCH_SIZE,
    BLANK_BARS,
    CACHE_PAD,
    CACHE_SIZE,
    COMMON_SOURCE,
    EMPTY_CONF_MAX,
    EPOCHS,
    GRAD_CLIP,
    HEAD_INIT_SCALE,
    IMAGE_SIZE,
    LABEL_SMOOTHING,
    LR,
    MAX_CROPS_PER_PHOTO,
    MODE,
    MODEL_NAME,
    PRETRAINED,
    RRC_SCALE,
    RUN_LOCK,
    RUN_NAME,
    RUN_TAG,
    SEED,
    SELECT_RULE,
    SELECT_TAU,
    SMOKE,
    TAU_TRAIN,
    TEMPLATES,
    USE_WANDB,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    cc,
    os,
    time,
):
    # W&B run with a fixed id (= run name) + resume="allow": a restarted job continues the same curves
    _config = {
        "notebook": f"03_train_{BACKBONE}", "notebook_format": "marimo", "backbone": BACKBONE, "mode": MODE,
        "run_tag": RUN_TAG, "seed": SEED, "smoke": SMOKE, "model": MODEL_NAME, "pretrained": PRETRAINED,
        "templates": TEMPLATES, "head_init_scale": HEAD_INIT_SCALE, "image_size": IMAGE_SIZE, "epochs": EPOCHS,
        "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY, "warmup_steps": WARMUP_STEPS,
        "grad_clip": GRAD_CLIP, "label_smoothing": LABEL_SMOOTHING, "rrc_scale": list(RRC_SCALE),
        "tau_train": TAU_TRAIN, "max_crops_per_photo": MAX_CROPS_PER_PHOTO, "empty_conf_max": EMPTY_CONF_MAX,
        "select_tau": SELECT_TAU, "select_rule": SELECT_RULE, "blank_bars": BLANK_BARS,
        "cache_pad": CACHE_PAD, "cache_size": CACHE_SIZE, "git_commit": COMMON_SOURCE["commit"],
    }
    if USE_WANDB:
        import wandb as _wandb

        os.environ["WANDB_BASE_URL"] = cc.WANDB_BASE_URL
        _kw = dict(entity=cc.WANDB_ENTITY, project=cc.WANDB_PROJECT, group=cc.WANDB_GROUP, name=RUN_NAME,
                   job_type="train", config=_config, resume="allow", reinit=True,
                   tags=[cc.WANDB_GROUP, "train", f"mode:{MODE}", f"backbone:{BACKBONE}", f"seed:{SEED}"])
        try:
            RUN = _wandb.init(id=RUN_NAME, **_kw)
        except Exception as _err:  # W&B never reuses the id of a deleted run
            _alt = f"{RUN_NAME}-r{time.strftime('%m%d%H%M')}"
            print(f"[wandb] id {RUN_NAME} not usable ({str(_err)[:120]}): logging to {_alt}")
            _kw["tags"] = _kw["tags"] + ["id-fallback"]
            RUN = _wandb.init(id=_alt, **_kw)
        print(f"[wandb] run {RUN.id}: {RUN.url}")
    else:
        RUN = None
    print("run lock:", RUN_LOCK)
    return (RUN,)


@app.cell
def _(INDEX_DIR, RUN, USE_WANDB, cc, meta, pd):
    _photos_path = INDEX_DIR / "photos_index.csv.gz"
    _crops_path = INDEX_DIR / "crops_index.csv.gz"
    if not (_photos_path.is_file() and _crops_path.is_file()):
        assert USE_WANDB, "crop index missing and W&B is off: add the key (or run notebook 02 here)"
        cc.fetch_artifact("crop-index", INDEX_DIR, run=RUN)
    PHOTOS = pd.read_csv(_photos_path, dtype={"filename": str, "split": str})
    CROPS = pd.read_csv(_crops_path, dtype={"filename": str, "split": str})
    assert len(PHOTOS) == len(meta) and set(PHOTOS["filename"]) == set(meta["filename"])
    print(f"photos {len(PHOTOS):,} | crops {len(CROPS):,}")
    return CROPS, PHOTOS


@app.cell
def _(mo):
    mo.md(
        r"""
        ### Crop cache (crop mode only)

        Uses notebook 02's cache if this machine has it (`crops/pad20_px378/`, complete). Otherwise it builds
        the same cache here from the crop index: square crops with padding 0.2, 378 px JPEGs, every split
        (CPU only, ~10-20 min, resumable, it checks the disk space first). Whole mode skips this.
        """
    )
    return


@app.cell
def _(
    CACHE_CHUNK,
    CACHE_PAD,
    CACHE_QUALITY,
    CACHE_SIZE,
    CROPS,
    DS_DIR,
    DataLoader,
    Dataset,
    Image,
    LOADER_WORKERS,
    MODE,
    SEED,
    TQDM_INTERVAL,
    WORK_DIR,
    cc,
    io,
    json,
    np,
    shutil,
    tqdm,
):
    CACHE_DIR = WORK_DIR / "crops" / f"pad{round(100 * CACHE_PAD):02d}_px{CACHE_SIZE}"


    def crop_path(crop_id):
        return CACHE_DIR / f"{int(crop_id) // 10000:03d}" / f"{int(crop_id)}.jpg"


    def make_crop(img, box):
        return img.crop(cc.square_crop_box(box, img.width, img.height, pad=CACHE_PAD)).resize(
            (CACHE_SIZE, CACHE_SIZE), Image.BICUBIC)


    class CacheWriter(Dataset):
        """One item per photo: writes all of its crops as JPEGs, returns how many."""

        def __init__(self, groups):
            self.groups = groups  # [(filename, array of [crop_id, x, y, w, h])]

        def __len__(self):
            return len(self.groups)

        def __getitem__(self, i):
            name, rows = self.groups[i]
            with Image.open(cc.image_path(DS_DIR, name)) as img:
                img = img.convert("RGB")
                for crop_id, x, y, w, h in rows:
                    out = crop_path(crop_id)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    make_crop(img, (x, y, w, h)).save(out, quality=CACHE_QUALITY)
            return len(rows)


    def cache_is_complete():
        info_path = CACHE_DIR / "cache_info.json"
        if not info_path.is_file():
            return False
        info = json.loads(info_path.read_text())
        return bool(info.get("complete")) and info.get("n_crops") == len(CROPS) and info.get("size") == CACHE_SIZE


    if MODE == "crop" and not cache_is_complete():
        print(f"no complete crop cache at {CACHE_DIR}: building it here")
        (CACHE_DIR / "done").mkdir(parents=True, exist_ok=True)
        _groups = [(_f, _g[["crop_id", "x", "y", "w", "h"]].to_numpy())
                   for _f, _g in CROPS.groupby("filename", sort=False)]
        _chunks = [_groups[_i:_i + CACHE_CHUNK] for _i in range(0, len(_groups), CACHE_CHUNK)]
        _sizes = []
        for _, _r in CROPS.sample(min(100, len(CROPS)), random_state=SEED).iterrows():
            with Image.open(cc.image_path(DS_DIR, _r["filename"])) as _img:
                _buf = io.BytesIO()
                make_crop(_img.convert("RGB"), (_r["x"], _r["y"], _r["w"], _r["h"])).save(
                    _buf, "JPEG", quality=CACHE_QUALITY)
                _sizes.append(_buf.tell())
        _need_gb = float(np.mean(_sizes)) * len(CROPS) / 1e9
        _free_gb = shutil.disk_usage(CACHE_DIR).free / 1e9
        print(f"{len(CROPS):,} crops from {len(_groups):,} photos ≈ {_need_gb:.1f} GB | free {_free_gb:.1f} GB")
        assert _need_gb * 1.2 < _free_gb, "not enough disk space for the crop cache"
        for _k, _chunk in enumerate(tqdm(_chunks, desc="crop cache chunks", mininterval=TQDM_INTERVAL)):
            _marker = CACHE_DIR / "done" / f"chunk_{_k:04d}.json"
            if _marker.is_file():
                continue
            _loader = DataLoader(CacheWriter(_chunk), batch_size=None, num_workers=LOADER_WORKERS,
                                 multiprocessing_context="fork")
            _marker.write_text(json.dumps({"photos": len(_chunk), "crops": int(sum(_loader))}))
        _complete = all((CACHE_DIR / "done" / f"chunk_{_k:04d}.json").is_file() for _k in range(len(_chunks)))
        (CACHE_DIR / "cache_info.json").write_text(json.dumps(
            {"pad": CACHE_PAD, "size": CACHE_SIZE, "quality": CACHE_QUALITY, "n_crops": int(len(CROPS)),
             "crop_min_conf": float(CROPS["conf"].min()), "complete": _complete,
             "path_rule": "<crop_id // 10000 as 3 digits>/<crop_id>.jpg", "built_by": "03_train"}, indent=2))
    if MODE == "crop":
        assert cache_is_complete(), "crop cache incomplete: rerun to continue building it"
        CACHE_INFO = json.loads((CACHE_DIR / "cache_info.json").read_text())
        print(f"crop cache ready: {CACHE_DIR} ({CACHE_INFO['n_crops']:,} crops, padding {CACHE_INFO['pad']})")
    else:
        CACHE_INFO = None
        print("whole mode: no crop cache needed")
    return CACHE_INFO, crop_path


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2 · Training and evaluation items

        Each item is an image path, a label and (if `BLANK_BARS > 0`) the rows to blank, as fractions of the
        loaded image's height. In crop mode the bar rows are mapped from the photo into each crop.
        """
    )
    return


@app.cell
def _(
    BLANK_BARS,
    CACHE_INFO,
    CROPS,
    DS_DIR,
    MAX_CROPS_PER_PHOTO,
    EMPTY_CONF_MAX,
    MODE,
    PHOTOS,
    RUN_DIR,
    SMOKE,
    SMOKE_EVAL_PHOTOS,
    TAU_TRAIN,
    cc,
    crop_path,
    np,
    pd,
):
    def item_table(photo_rows, crop_rows):
        """Items for photos (whole mode) or crops (crop mode): path, label, blanking rows, photo filename."""
        if MODE == "whole":
            out = pd.DataFrame({
                "path": [str(cc.image_path(DS_DIR, f)) for f in photo_rows["filename"]],
                "label": photo_rows["y"].to_numpy(),
                "filename": photo_rows["filename"].to_numpy(),
                "conf": 1.0,
            })
            out["blank_top"] = BLANK_BARS
            out["blank_bottom"] = 1.0 - BLANK_BARS
            return out.reset_index(drop=True)
        rows = crop_rows.merge(PHOTOS[["filename", "width", "height"]], on="filename", how="left",
                               validate="many_to_one")
        top, bottom = [], []
        for bx, by, bw, bh, width, height in rows[["x", "y", "w", "h", "width", "height"]].to_numpy():
            _, sq_top, _, sq_bottom = cc.square_crop_box((bx, by, bw, bh), int(width), int(height),
                                                         pad=CACHE_INFO["pad"])
            side = max(1, sq_bottom - sq_top)
            top.append(min(max((BLANK_BARS * height - sq_top) / side, 0.0), 1.0))
            bottom.append(min(max(((1 - BLANK_BARS) * height - sq_top) / side, 0.0), 1.0))
        return pd.DataFrame({
            "path": [str(crop_path(c)) for c in rows["crop_id"]],
            "label": rows["label"].to_numpy(),
            "filename": rows["filename"].to_numpy(),
            "conf": rows["conf"].to_numpy(),
            "crop_id": rows["crop_id"].to_numpy(),
            "blank_top": top,
            "blank_bottom": bottom,
        })


    # Training items: train split only
    _train_photos = PHOTOS[PHOTOS["split"] == "train"]
    if MODE == "whole":
        TRAIN_ITEMS = item_table(_train_photos, None)
    else:
        _c = CROPS[(CROPS["split"] == "train") & (CROPS["animal_rank"] < MAX_CROPS_PER_PHOTO)]
        _species = _c[~_c["is_empty"] & (_c["conf"] >= TAU_TRAIN)]
        _empties = _c[_c["is_empty"] & (_c["conf"] < EMPTY_CONF_MAX)]
        TRAIN_ITEMS = item_table(None, pd.concat([_species, _empties]).sort_values("crop_id"))
        print(f"species crops {len(_species):,} from {_species['filename'].nunique():,} photos | "
              f"empty crops {len(_empties):,} | left out: "
              f"{int((~_c['is_empty'] & (_c['conf'] < TAU_TRAIN)).sum()):,} weak species boxes, "
              f"{int((_c['is_empty'] & (_c['conf'] >= EMPTY_CONF_MAX)).sum()):,} confident empty boxes")

    # Evaluation photos (OOD val + ID val) and their items
    _eval = PHOTOS[PHOTOS["split"].isin(["val", "id_val"])]
    if SMOKE:
        _eval = pd.concat([_eval[_eval["split"] == _s].head(SMOKE_EVAL_PHOTOS // 2) for _s in ("val", "id_val")])
    EVAL_PHOTOS = _eval.reset_index(drop=True)
    EVAL_ITEMS = item_table(EVAL_PHOTOS, None if MODE == "whole"
                            else CROPS[CROPS["filename"].isin(EVAL_PHOTOS["filename"])])
    EVAL_ITEMS["photo_idx"] = EVAL_ITEMS["filename"].map(
        pd.Series(np.arange(len(EVAL_PHOTOS)), index=EVAL_PHOTOS["filename"]))

    # Protocol checks: training sees train only, evaluation sees val/id_val only, cameras disjoint
    _train_files = set(TRAIN_ITEMS["filename"])
    assert set(PHOTOS.loc[PHOTOS["filename"].isin(_train_files), "split"]) == {"train"}
    assert set(EVAL_PHOTOS["split"]) <= {"val", "id_val"} and EVAL_ITEMS["photo_idx"].notna().all()
    _train_cams = set(PHOTOS.loc[PHOTOS["filename"].isin(_train_files), "camera"])
    assert not (_train_cams & set(EVAL_PHOTOS.loc[EVAL_PHOTOS["split"] == "val", "camera"])), \
        "camera leakage into OOD val"
    assert TRAIN_ITEMS["label"].between(0, cc.N_CLASSES - 1).all()
    assert len(TRAIN_ITEMS) > 0 and len(EVAL_ITEMS) > 0, "empty training or evaluation set"
    EVAL_ITEMS.to_csv(RUN_DIR / "eval_items.csv.gz", index=False, compression="gzip")
    print(f"train items {len(TRAIN_ITEMS):,} ({TRAIN_ITEMS['label'].nunique()} classes) | eval photos "
          f"{EVAL_PHOTOS['split'].value_counts().to_dict()} | eval items {len(EVAL_ITEMS):,}")
    return EVAL_ITEMS, EVAL_PHOTOS, TRAIN_ITEMS, item_table


@app.cell
def _(mo):
    mo.md(r"""## 3 · Model: OpenAI CLIP ViT-L/14 @ 336 with a zero-shot-initialised head""")
    return


@app.cell
def _(
    BATCH_SIZE,
    CLASS_NAMES,
    DEVICE,
    EPOCHS,
    HEAD_INIT_SCALE,
    LR,
    MODEL_NAME,
    PRETRAINED,
    SEED,
    SMOKE,
    SMOKE_TRAIN_STEPS,
    TEMPLATES,
    TRAIN_ITEMS,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    math,
    nn,
    open_clip,
    torch,
):
    class Classifier(nn.Module):
        """CLIP image tower + linear head on unit-length features (head starts as the zero-shot classifier)."""

        def __init__(self, visual, text_head, scale):
            super().__init__()
            self.visual = visual
            self.head = nn.Linear(text_head.shape[1], text_head.shape[0])
            with torch.no_grad():
                self.head.weight.copy_(scale * text_head)
                self.head.bias.zero_()

        def forward(self, x):
            f = self.visual(x)
            return self.head(f / f.norm(dim=-1, keepdim=True))


    torch.manual_seed(SEED)
    _clip, _, _ = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    _clip = _clip.to(DEVICE).eval()
    _tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _per_template = []
        for _template in TEMPLATES:
            _emb = _clip.encode_text(_tokenizer([_template.format(_n) for _n in CLASS_NAMES]).to(DEVICE)).float()
            _per_template.append(_emb / _emb.norm(dim=-1, keepdim=True))
        _text = torch.stack(_per_template).mean(0)
    TEXT_HEAD = (_text / _text.norm(dim=-1, keepdim=True)).float()
    _clip.visual.set_grad_checkpointing(True)
    MODEL = Classifier(_clip.visual, TEXT_HEAD, HEAD_INIT_SCALE).to(DEVICE)
    del _clip, _text, _per_template, _emb  # drop the text tower
    torch.cuda.empty_cache()

    _decay = [_p for _n, _p in MODEL.named_parameters() if _p.ndim >= 2]
    _no_decay = [_p for _n, _p in MODEL.named_parameters() if _p.ndim < 2]
    OPTIMIZER = torch.optim.AdamW(
        [{"params": _decay, "weight_decay": WEIGHT_DECAY}, {"params": _no_decay, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.999), eps=1e-8,
    )
    STEPS_PER_EPOCH = SMOKE_TRAIN_STEPS if SMOKE else len(TRAIN_ITEMS) // BATCH_SIZE
    TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH


    def lr_factor(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        progress = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


    SCHEDULER = torch.optim.lr_scheduler.LambdaLR(OPTIMIZER, lr_factor)
    print(f"parameters {sum(_p.numel() for _p in MODEL.parameters()) / 1e6:.0f}M | steps/epoch {STEPS_PER_EPOCH:,} | "
          f"total {TOTAL_STEPS:,} | head {tuple(MODEL.head.weight.shape)}")
    return MODEL, OPTIMIZER, SCHEDULER, STEPS_PER_EPOCH


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4 · Data loading and a look at what the model is trained on

        Both modes squash the image to 336×336 (no centre crop, so nothing at the edges is lost), then
        training adds a random resized crop (scale 0.9-1) and a horizontal flip. Whole photos are decoded at
        half size (JPEG draft), which is still larger than 336 px.
        """
    )
    return


@app.cell
def _(
    DataLoader,
    Dataset,
    EVAL_ITEMS,
    IMAGE_SIZE,
    Image,
    ImageDraw,
    LOADER_WORKERS,
    MODE,
    RRC_SCALE,
    T,
    TRAIN_ITEMS,
    np,
    random,
    torch,
):
    # CLIP normalisation (DFN and OpenAI CLIP use the same)
    CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    TRAIN_TF = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomResizedCrop(IMAGE_SIZE, scale=RRC_SCALE, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])
    EVAL_TF = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


    class ItemImages(Dataset):
        """Loads item images (photo or cached crop), blanks the camera bars if asked, applies a transform."""

        def __init__(self, items, transform):
            self.paths = items["path"].tolist()
            self.labels = items["label"].to_numpy(dtype=np.int64)
            self.blank = items[["blank_top", "blank_bottom"]].to_numpy(dtype=np.float64)
            self.transform = transform

        def __len__(self):
            return len(self.paths)

        def load(self, i):
            with Image.open(self.paths[i]) as img:
                if MODE == "whole":
                    img.draft("RGB", (IMAGE_SIZE, IMAGE_SIZE))  # decode at reduced size, still >= IMAGE_SIZE
                img = img.convert("RGB")
            top, bottom = self.blank[i]
            if top > 0 or bottom < 1:
                draw = ImageDraw.Draw(img)
                if top > 0:
                    draw.rectangle([0, 0, img.width, int(round(top * img.height))], fill=(0, 0, 0))
                if bottom < 1:
                    draw.rectangle([0, int(round(bottom * img.height)), img.width, img.height], fill=(0, 0, 0))
            return img

        def __getitem__(self, i):
            return self.transform(self.load(i)), self.labels[i]


    def seed_worker(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed)
        random.seed(seed)


    def make_loader(dataset, batch_size, shuffle, seed=0):
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle,
            num_workers=LOADER_WORKERS, multiprocessing_context="fork", pin_memory=True,
            persistent_workers=False, prefetch_factor=4, worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed),
        )


    TRAIN_SET = ItemImages(TRAIN_ITEMS, TRAIN_TF)
    EVAL_SET = ItemImages(EVAL_ITEMS, EVAL_TF)
    return CLIP_MEAN, CLIP_STD, EVAL_SET, EVAL_TF, ItemImages, TRAIN_SET, make_loader


@app.cell
def _(
    BLANK_BARS,
    CLASS_NAMES,
    CLIP_MEAN,
    CLIP_STD,
    FIG_DIR,
    MODE,
    SEED,
    TRAIN_ITEMS,
    TRAIN_SET,
    io,
    mo,
    np,
    plt,
):
    # What the model sees: 12 random training items after augmentation (de-normalised)
    _idx = np.random.default_rng(SEED).choice(len(TRAIN_SET), size=min(12, len(TRAIN_SET)), replace=False)
    _fig, _axes = plt.subplots(2, 6, figsize=(15, 5.6), squeeze=False)
    for _ax in _axes.ravel():
        _ax.axis("off")
    for _ax, _i in zip(_axes.ravel(), _idx):
        _x, _y = TRAIN_SET[int(_i)]
        _img = (_x.permute(1, 2, 0).numpy() * np.array(CLIP_STD) + np.array(CLIP_MEAN)).clip(0, 1)
        _ax.imshow(_img)
        _ax.set_title(f"{CLASS_NAMES[int(_y)][:22]}\nconf {TRAIN_ITEMS['conf'].iloc[int(_i)]:.2f}", fontsize=7)
    _fig.suptitle(f"Training inputs ({MODE} mode, after augmentation{', bars blanked' if BLANK_BARS else ''})")
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / f"train_inputs_{MODE}.png", dpi=100, bbox_inches="tight")
    _buf = io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(_fig)
    INPUTS_FIG_DONE = True  # the resume cell waits for this: same RNG order as the original notebook
    mo.image(_buf.getvalue())
    return (INPUTS_FIG_DONE,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 5 · Evaluation (OOD val + ID val, every epoch)

        Photo-level predictions. Whole mode: argmax of the photo's logits. Crop mode: photos without a box
        ≥ `SELECT_TAU` are *empty*; otherwise `SELECT_RULE` combines the photo's crops (same rule as G0).
        Macro F1 is the WILDS one (classes present in the split), in points.
        """
    )
    return


@app.cell
def _(
    DEVICE,
    EVAL_BATCH,
    EVAL_ITEMS,
    EVAL_PHOTOS,
    MODE,
    SELECT_RULE,
    SELECT_TAU,
    TQDM_INTERVAL,
    cc,
    make_loader,
    np,
    torch,
    tqdm,
):
    @torch.no_grad()
    def eval_logits(model, dataset):
        """Logits (float32 numpy) for every item of an evaluation dataset, in order."""
        model.eval()
        out = []
        for x, _ in tqdm(make_loader(dataset, EVAL_BATCH, shuffle=False), desc="eval", leave=False,
                         mininterval=TQDM_INTERVAL):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out.append(model(x.to(DEVICE, non_blocking=True)).float().cpu())
        return torch.cat(out).numpy()


    def photo_predictions(logits, items, n_photos, tau=SELECT_TAU, rule=SELECT_RULE):
        """One predicted class per photo from item logits (see the markdown above)."""
        if MODE == "whole":
            pred = np.full(n_photos, cc.EMPTY_Y)
            pred[items["photo_idx"].to_numpy()] = logits.argmax(1)
            return pred
        pred = np.full(n_photos, cc.EMPTY_Y)
        keep = items["conf"].to_numpy() >= tau
        if not keep.any():
            return pred
        lg = logits[keep].astype(np.float64)
        photo, conf = items["photo_idx"].to_numpy()[keep], items["conf"].to_numpy()[keep]
        if rule == "top":
            order = np.lexsort((-conf, photo))
            first = order[np.r_[True, photo[order][1:] != photo[order][:-1]]]
            pred[photo[first]] = lg[first].argmax(1)
        else:
            prob = np.exp(lg - lg.max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            sums = np.zeros((n_photos, lg.shape[1]))
            np.add.at(sums, photo, prob)
            has = np.bincount(photo, minlength=n_photos) > 0
            pred[has] = sums[has].argmax(1)
        return pred


    def evaluate(logits):
        """Photo-level metrics on OOD val (incl. day / infrared) and ID val."""
        pred = photo_predictions(logits, EVAL_ITEMS, len(EVAL_PHOTOS))
        y = EVAL_PHOTOS["y"].to_numpy()
        out = {}
        for split, key in (("val", "ood_val"), ("id_val", "id_val")):
            m = (EVAL_PHOTOS["split"] == split).to_numpy()
            out[f"{key}_macro_f1"] = 100 * cc.macro_f1(y[m], pred[m])
            out[f"{key}_accuracy"] = 100 * cc.accuracy(y[m], pred[m])
        for light in ("day", "infrared"):
            m = ((EVAL_PHOTOS["split"] == "val") & (EVAL_PHOTOS["light"] == light)).to_numpy()
            if m.any():
                out[f"ood_val_{light}_macro_f1"] = 100 * cc.macro_f1(y[m], pred[m])
        m = (EVAL_PHOTOS["split"] == "val").to_numpy()
        out["ood_val_pred_empty_%"] = 100 * float((pred[m] == cc.EMPTY_Y).mean())
        return {k: round(v, 3) for k, v in out.items()}
    return eval_logits, evaluate


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 6 · Resume state

        If `last.pt` exists in the run folder, the model, optimizer, schedule, RNG and history continue from
        the last finished epoch. Otherwise the zero-shot model is evaluated first (epoch 0: whole mode = zero-shot
        whole photos, crop mode = zero-shot crops, i.e. a G0 comparison for this backbone).
        """
    )
    return


@app.cell
def _(
    EVAL_SET,
    INPUTS_FIG_DONE,
    LOGIT_DIR,
    MODEL,
    OPTIMIZER,
    RUN,
    RUN_DIR,
    RUN_LOCK,
    SCHEDULER,
    eval_logits,
    evaluate,
    json,
    np,
    random,
    time,
    torch,
):
    LAST_PATH = RUN_DIR / "last.pt"
    BEST_PATH = RUN_DIR / "best_model.pt"
    assert RUN_LOCK.is_file() and INPUTS_FIG_DONE
    if LAST_PATH.is_file():
        _state = torch.load(LAST_PATH, map_location="cpu", weights_only=False)
        MODEL.load_state_dict(_state["model"])
        OPTIMIZER.load_state_dict(_state["optimizer"])
        SCHEDULER.load_state_dict(_state["scheduler"])
        torch.set_rng_state(_state["rng"]["torch"])
        torch.cuda.set_rng_state(_state["rng"]["cuda"])
        np.random.set_state(_state["rng"]["numpy"])
        random.setstate(_state["rng"]["python"])
        HISTORY = _state["history"]
        START_EPOCH = _state["epoch"] + 1
        del _state
        print(f"resumed after epoch {START_EPOCH - 1}: best OOD-val macro F1 so far "
              f"{max(_h['ood_val_macro_f1'] for _h in HISTORY):.2f}")
    else:
        _t0 = time.time()
        _logits = eval_logits(MODEL, EVAL_SET)
        HISTORY = [{"epoch": 0, "step": 0, "train_loss": float("nan"), **evaluate(_logits),
                    "eval_s": time.time() - _t0}]
        np.savez_compressed(LOGIT_DIR / "epoch00.npz", logits=_logits.astype(np.float16))
        START_EPOCH = 1
        print("epoch 0 (zero-shot head, no training):", json.dumps(HISTORY[0], indent=1))
        if RUN is not None:
            RUN.log({f"val/{_k}": _v for _k, _v in HISTORY[0].items() if _k not in ("epoch", "step")} | {"epoch": 0})
    return BEST_PATH, HISTORY, LAST_PATH, START_EPOCH


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 7 · Training (resumable)

        Per epoch: train, evaluate, save `logits/epochNN.npz`, `metrics.csv`, `best_model.pt` when OOD-val
        macro F1 improves, then the full checkpoint `last.pt`. The first progress line prints the speed and
        the estimated time per epoch.
        """
    )
    return


@app.cell
def _(
    BATCH_SIZE,
    BEST_PATH,
    DEVICE,
    EPOCHS,
    EVAL_SET,
    GRAD_CLIP,
    HISTORY,
    LABEL_SMOOTHING,
    LAST_PATH,
    LOGIT_DIR,
    MODEL,
    OPTIMIZER,
    RUN,
    RUN_DIR,
    SCHEDULER,
    SEED,
    START_EPOCH,
    STEPS_PER_EPOCH,
    TQDM_INTERVAL,
    TRAIN_SET,
    eval_logits,
    evaluate,
    json,
    make_loader,
    nn,
    np,
    pd,
    random,
    time,
    torch,
    tqdm,
):
    _loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    _best = max([_h["ood_val_macro_f1"] for _h in HISTORY if _h["epoch"] >= 1], default=-1.0)  # trained epochs only
    for _epoch in range(START_EPOCH, EPOCHS + 1):
        MODEL.train()
        _loader = make_loader(TRAIN_SET, BATCH_SIZE, shuffle=True, seed=SEED * 1000 + _epoch)
        _t0, _seen, _loss_sum, _n = time.time(), 0, 0.0, 0
        _bar = tqdm(_loader, total=STEPS_PER_EPOCH, desc=f"epoch {_epoch}/{EPOCHS}", mininterval=TQDM_INTERVAL)
        for _step_in_epoch, (_x, _y) in enumerate(_bar):
            if _step_in_epoch >= STEPS_PER_EPOCH:
                break
            _x, _y = _x.to(DEVICE, non_blocking=True), _y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _loss = _loss_fn(MODEL(_x).float(), _y)
            OPTIMIZER.zero_grad(set_to_none=True)
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(MODEL.parameters(), GRAD_CLIP)
            OPTIMIZER.step()
            SCHEDULER.step()
            _seen += len(_y)
            _loss_sum += float(_loss.detach()) * len(_y)
            _n += len(_y)
            _global = (_epoch - 1) * STEPS_PER_EPOCH + _step_in_epoch + 1
            if _step_in_epoch == 50:
                _ips = _seen / (time.time() - _t0)
                print(f"speed {_ips:.0f} images/s -> ~{STEPS_PER_EPOCH * BATCH_SIZE / _ips / 60:.0f} min per epoch, "
                      f"~{(EPOCHS - _epoch + 1) * STEPS_PER_EPOCH * BATCH_SIZE / _ips / 3600:.1f} h left "
                      f"(+ evaluation) | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB",
                      flush=True)
            if _global % 50 == 0:
                _bar.set_postfix(loss=f"{_loss_sum / _n:.3f}", lr=f"{SCHEDULER.get_last_lr()[0]:.2e}")
                if RUN is not None:
                    RUN.log({"train/loss": _loss_sum / _n, "train/lr": SCHEDULER.get_last_lr()[0],
                             "train/images_per_s": _seen / (time.time() - _t0), "step": _global})
        _train_s = time.time() - _t0
        _t1 = time.time()
        _logits = eval_logits(MODEL, EVAL_SET)
        _row = {"epoch": _epoch, "step": _epoch * STEPS_PER_EPOCH, "train_loss": _loss_sum / max(1, _n),
                **evaluate(_logits), "train_s": _train_s, "eval_s": time.time() - _t1}
        HISTORY.append(_row)
        np.savez_compressed(LOGIT_DIR / f"epoch{_epoch:02d}.npz", logits=_logits.astype(np.float16))
        pd.DataFrame(HISTORY).to_csv(RUN_DIR / "metrics.csv", index=False)
        if _row["ood_val_macro_f1"] > _best:
            _best = _row["ood_val_macro_f1"]
            _tmp = BEST_PATH.with_suffix(".tmp")
            torch.save({_k: _v.to(torch.bfloat16) for _k, _v in MODEL.state_dict().items()}, _tmp)
            _tmp.rename(BEST_PATH)
            (RUN_DIR / "best.json").write_text(json.dumps(_row, indent=2))
        _tmp = LAST_PATH.with_suffix(".tmp")
        torch.save({"epoch": _epoch, "model": MODEL.state_dict(), "optimizer": OPTIMIZER.state_dict(),
                    "scheduler": SCHEDULER.state_dict(), "history": HISTORY,
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                            "numpy": np.random.get_state(), "python": random.getstate()}}, _tmp)
        _tmp.rename(LAST_PATH)
        print(f"epoch {_epoch}: loss {_row['train_loss']:.3f} | OOD val macro F1 {_row['ood_val_macro_f1']:.2f} "
              f"(day {_row.get('ood_val_day_macro_f1', float('nan')):.2f}, "
              f"IR {_row.get('ood_val_infrared_macro_f1', float('nan')):.2f}) | "
              f"ID val {_row['id_val_macro_f1']:.2f} | best {_best:.2f} | "
              f"{(_train_s + _row['eval_s']) / 60:.0f} min", flush=True)
        if RUN is not None:
            RUN.log({f"val/{_k}": _v for _k, _v in _row.items() if _k not in ("epoch", "step")} | {"epoch": _epoch})
    TRAINING_DONE = len(HISTORY) - 1 >= EPOCHS
    if TRAINING_DONE:
        (RUN_DIR / "done.json").write_text(json.dumps({"epochs": EPOCHS, "best_ood_val_macro_f1": _best}))
    FINAL_HISTORY = list(HISTORY)  # explicit output, so every later cell runs after training
    print("training complete" if TRAINING_DONE else "training not complete: rerun to continue", flush=True)
    return FINAL_HISTORY, TRAINING_DONE


@app.cell
def _(mo):
    mo.md(r"""## 8 · Training curves and the selected epoch""")
    return


@app.cell
def _(FIG_DIR, FINAL_HISTORY, RUN_NAME, io, mo, pd, plt):
    METRICS = pd.DataFrame(FINAL_HISTORY)
    _trained = METRICS[METRICS["epoch"] >= 1]
    BEST_ROW = (_trained if len(_trained) else METRICS).sort_values("ood_val_macro_f1", ascending=False).iloc[0]
    _fig, _axes = plt.subplots(1, 3, figsize=(17, 4))
    _axes[0].plot(METRICS["epoch"], METRICS["train_loss"], "o-")
    _axes[0].set_title("training loss")
    for _k, _lab in (("ood_val_macro_f1", "OOD val"), ("id_val_macro_f1", "ID val")):
        _axes[1].plot(METRICS["epoch"], METRICS[_k], "o-", label=_lab)
    _axes[1].axvline(BEST_ROW["epoch"], color="0.6", ls=":")
    _axes[1].set_title("macro F1 (photo level)")
    _axes[1].legend()
    for _k, _lab in (("ood_val_day_macro_f1", "day"), ("ood_val_infrared_macro_f1", "infrared")):
        if _k in METRICS:
            _axes[2].plot(METRICS["epoch"], METRICS[_k], "o-", label=_lab)
    _axes[2].set_title("OOD val macro F1: day vs infrared")
    _axes[2].legend()
    for _ax in _axes:
        _ax.set_xlabel("epoch (0 = zero-shot)")
    _fig.suptitle(f"{RUN_NAME}: best epoch {int(BEST_ROW['epoch'])}, "
                  f"OOD val macro F1 {BEST_ROW['ood_val_macro_f1']:.2f}")
    _fig.tight_layout()
    CURVES_PNG = FIG_DIR / f"train_curves_{RUN_NAME}.png"
    _fig.savefig(CURVES_PNG, dpi=110, bbox_inches="tight")
    _buf = io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(_fig)
    print(METRICS.drop(columns=["step"]).round(2).to_string(index=False))
    mo.image(_buf.getvalue())
    return BEST_ROW, CURVES_PNG, METRICS


@app.cell
def _(mo):
    mo.md(r"""## 9 · Upload the best model and the validation logits (for notebook 04)""")
    return


@app.cell
def _(
    BACKBONE,
    BEST_PATH,
    BEST_ROW,
    BLANK_BARS,
    CACHE_INFO,
    LOGIT_DIR,
    MODE,
    MODEL_NAME,
    PRETRAINED,
    RUN,
    RUN_DIR,
    RUN_NAME,
    RUN_TAG_FULL,
    SEED,
    SELECT_RULE,
    SELECT_TAU,
    SMOKE,
    TRAINING_DONE,
    UPLOAD_MODEL,
    cc,
):
    _best_epoch = int(BEST_ROW["epoch"])
    ARTIFACT_META = {"run": RUN_NAME, "backbone": BACKBONE, "model": MODEL_NAME, "pretrained": PRETRAINED,
                     "mode": MODE, "seed": SEED, "best_epoch": _best_epoch,
                     "best_ood_val_macro_f1": float(BEST_ROW["ood_val_macro_f1"]),
                     "select_tau": SELECT_TAU, "select_rule": SELECT_RULE, "blank_bars": BLANK_BARS,
                     "cache_pad": None if CACHE_INFO is None else CACHE_INFO["pad"]}
    UPLOADED = []
    if RUN is not None and not SMOKE and TRAINING_DONE:
        cc.log_artifact(RUN, f"cropclip-vallogits-{RUN_TAG_FULL}", "val-logits",
                        [RUN_DIR / "metrics.csv", RUN_DIR / "eval_items.csv.gz",
                         LOGIT_DIR / f"epoch{_best_epoch:02d}.npz"], ARTIFACT_META)
        UPLOADED.append(f"cropclip-vallogits-{RUN_TAG_FULL}")
        if UPLOAD_MODEL and BEST_PATH.is_file():
            cc.log_artifact(RUN, f"cropclip-model-{RUN_TAG_FULL}", "model", [BEST_PATH, RUN_DIR / "best.json"],
                            ARTIFACT_META)
            UPLOADED.append(f"cropclip-model-{RUN_TAG_FULL}")
    else:
        print("not uploading (W&B off, smoke run, or training not complete)")
    return ARTIFACT_META, UPLOADED


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 10 · Optional: ID test + OOD test logits of the best epoch (for 04)

        Off by default (`CROPCLIP_EXPORT_TEST_LOGITS=1` to enable). This only computes and saves logits;
        **no test metric is computed here**. Notebook 04 scores OOD test once per final configuration (plan D7)
        and records it in the plan's test-run log.
        """
    )
    return


@app.cell
def _(
    ARTIFACT_META,
    BEST_PATH,
    CROPS,
    EVAL_TF,
    EXPORT_TEST_LOGITS,
    ItemImages,
    MODE,
    MODEL,
    PHOTOS,
    RUN,
    RUN_DIR,
    RUN_TAG_FULL,
    TRAINING_DONE,
    UPLOADED,
    cc,
    eval_logits,
    item_table,
    np,
    pd,
    torch,
):
    TEST_EXPORTED = False
    if EXPORT_TEST_LOGITS and TRAINING_DONE:
        MODEL.load_state_dict({_k: _v.float() for _k, _v in torch.load(BEST_PATH, map_location="cpu").items()})
        _test_photos = PHOTOS[PHOTOS["split"].isin(["id_test", "test"])].reset_index(drop=True)
        _test_items = item_table(_test_photos, None if MODE == "whole"
                                 else CROPS[CROPS["filename"].isin(_test_photos["filename"])])
        _test_items["photo_idx"] = _test_items["filename"].map(
            pd.Series(np.arange(len(_test_photos)), index=_test_photos["filename"]))
        _test_logits = eval_logits(MODEL, ItemImages(_test_items, EVAL_TF))
        _test_items.to_csv(RUN_DIR / "test_items.csv.gz", index=False, compression="gzip")
        np.savez_compressed(RUN_DIR / "test_logits_best.npz", logits=_test_logits.astype(np.float16))
        print(f"saved test logits for {len(_test_items):,} items (not scored)")
        if RUN is not None:
            cc.log_artifact(RUN, f"cropclip-testlogits-{RUN_TAG_FULL}", "test-logits",
                            [RUN_DIR / "test_items.csv.gz", RUN_DIR / "test_logits_best.npz"], ARTIFACT_META)
        TEST_EXPORTED = True
    else:
        print("test logits not exported (EXPORT_TEST_LOGITS is off or training not complete)")
    print("artifacts uploaded:", UPLOADED or "none")
    return (TEST_EXPORTED,)


@app.cell
def _(mo):
    mo.md(r"""## 11 · Summary""")
    return


@app.cell
def _(
    ARTIFACT_META,
    COMMON_SOURCE,
    CURVES_PNG,
    EVAL_ITEMS,
    BEST_ROW,
    METRICS,
    RUN,
    RUN_DIR,
    RUN_LOCK,
    TEST_EXPORTED,
    TRAINING_DONE,
    TRAIN_ITEMS,
    UPLOADED,
    json,
    np,
):
    TRAIN_SUMMARY = {
        **ARTIFACT_META,
        "epochs_done": int(METRICS["epoch"].max()),
        "training_done": TRAINING_DONE,
        "n_train_items": int(len(TRAIN_ITEMS)),
        "n_eval_items": int(len(EVAL_ITEMS)),
        "best": {_k: (float(_v) if isinstance(_v, (int, float, np.floating, np.integer)) else _v)
                 for _k, _v in BEST_ROW.items()},
        "zero_shot_ood_val_macro_f1": float(METRICS.loc[METRICS["epoch"] == 0, "ood_val_macro_f1"].iloc[0]),
        "artifacts": UPLOADED,
        "test_logits_exported": TEST_EXPORTED,
        "git_commit": COMMON_SOURCE["commit"],
    }
    (RUN_DIR / "train_summary.json").write_text(json.dumps(TRAIN_SUMMARY, indent=2, default=str))
    if RUN is not None:
        try:
            import wandb as _wandb

            RUN.log({"train/curves": _wandb.Image(str(CURVES_PNG))})
            RUN.summary.update({f"best/{_k}": _v for _k, _v in TRAIN_SUMMARY["best"].items()})
        except Exception as _err:  # never let W&B bookkeeping break the end of the run
            print("[wandb] summary update failed:", _err)
        RUN.finish()
    RUN_LOCK.unlink(missing_ok=True)
    print(f"DONE {RUN_DIR.name}: training_done={TRAINING_DONE} | best epoch {int(BEST_ROW['epoch'])} | "
          f"OOD val macro F1 {BEST_ROW['ood_val_macro_f1']:.2f} | summary {RUN_DIR / 'train_summary.json'}")
    TRAIN_SUMMARY
    return


if __name__ == "__main__":
    app.run()
