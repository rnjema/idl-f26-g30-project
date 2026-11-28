"""Modal app for the NCS loop-recipe cell runner — the `cell_run` entry point built in WP4.

Mirrors scripts/modal_autoft.py (same image recipe, volume pattern, W&B secret, IWILD_GPU
GPU selection, periodic volume commits) but drives the NCS cell trainer
(iwild/modeling/cell_train.py) instead of the AutoFT CLI, and uses a dedicated checkpoint
volume so loop-lane artifacts never mix with AutoFT ones:

- **Data volume** `iwildcam-data`: shared with the AutoFT app; the dataset is already
  downloaded and verified there (modal_autoft.py::download_data — reused, not duplicated).
- **Checkpoint volume** `iwildcam-loop-ckpts`: created on first use (create_if_missing, no
  CLI step); holds `loop/<lane>/<cell>/s<seed>/` with epoch_ckpt/{last,best}.pt, logits/,
  features/, eval_input.npz, results_bundle/ and run_record.json. Resume is on by default:
  relaunch the identical command after a preemption or the 24 h per-job cap and the trainer
  continues from epoch_ckpt/last.pt (epoch and batch index).
- Periodic volume commits every 10 min inside the job, plus a final commit on completion
  *and* on failure, so a preemption loses at most the last few minutes of checkpointing.
- Preregistrations: `reports/ascollab/prereg/*.json` is shipped into the image when present
  in the checkout and seeded onto the checkpoint volume at job start, never overwriting an
  existing file — a frozen prereg already on the volume always wins. `--prereg prereg_X2_L1`
  then resolves exactly as it does locally (A4 manifest-hash chain intact).

One-time setup (identical to modal_autoft.py):

    pip install modal
    modal setup
    modal secret create wandb \
        WANDB_API_KEY=... WANDB_PROJECT=... WANDB_ENTITY=...

Run from the repo root, with MODAL_ENVIRONMENT selecting the target environment (default
'main'; there is no --environment flag on `modal run`):

    # 0) one-time loop-lane data prep: build + verify the slab manifest on the data volume
    modal run scripts/modal_loop.py::build_slabs

    # standard launch command (team runbook Section 7)
    IWILD_GPU=A100 MODAL_ENVIRONMENT=main \
      modal run --detach scripts/modal_loop.py::cell_run \
        --lane L1 --cell A+L+R --seed 3 --lr-mult 1.0 --prereg prereg_X2_L1

    # smoke first on a new lane/GPU combination (relaxed slab-SIZE asserts only)
    IWILD_GPU=A100 modal run scripts/modal_loop.py::cell_run \
        --lane L1 --cell A --seed 0 --smoke --limit-steps 50 --no-wandb

GPU is chosen with IWILD_GPU (A100 default | A100-80GB | L4 | H100 | "" for CPU). Pin one
GPU type per lane for the lane's whole lifetime — the same one-pinned-type discipline as the
AWS path (A11's attempts file is AWS-specific; on Modal the pin is launch discipline, and the
GPU type is visible in the W&B run and Modal logs).
"""

import os
import threading
import time
from pathlib import Path

import modal

app = modal.App("idl-f26-g30-loop")

# All Modal resources (volumes, the 'wandb' secret) are scoped to this environment.
# Modal sets MODAL_ENVIRONMENT inside containers; set it in your shell too so the
# local launcher and the remote job agree (see module docstring).
ENVIRONMENT = os.environ.get("MODAL_ENVIRONMENT", "main")


# GPU for the training entrypoint: chosen via IWILD_GPU because `modal run` in this SDK
# version has no --gpu flag and @app.function takes a plain string.
#   IWILD_GPU=L4 MODAL_ENVIRONMENT=main modal run --detach scripts/modal_loop.py::cell_run ...
def _gpu() -> str | None:
    return os.environ.get("IWILD_GPU", "A100").strip() or None


DATA_VOLUME_NAME = "iwildcam-data"
CKPT_VOLUME_NAME = "iwildcam-loop-ckpts"
COMMIT_INTERVAL_S = 600

data_volume = modal.Volume.from_name(
    DATA_VOLUME_NAME, create_if_missing=True, environment_name=ENVIRONMENT
)
ckpt_volume = modal.Volume.from_name(
    CKPT_VOLUME_NAME, create_if_missing=True, environment_name=ENVIRONMENT
)

# Image recipe identical to scripts/modal_autoft.py (pinned cu128 torch from the PyTorch
# index, then requirements-modal.txt — which carries timm for the loop backbones). Keeping
# the builders identical maximises layer-cache sharing between the two apps. All
# add_local_* calls stay last; files are layered at container startup, keeping the image
# cache valid across local edits.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.11.0",
        "torchvision==0.26.0",
        extra_options="--index-url https://download.pytorch.org/whl/cu128",
    )
    .pip_install_from_requirements("requirements-modal.txt")
    .add_local_python_source("iwild")
    .add_local_dir(
        "iwild/modeling/iwildcam_metadata",
        "/root/iwild/modeling/iwildcam_metadata",
    )
    .add_local_file(
        "iwild/modeling/autoft_hparams_iwildcam.json",
        "/root/iwild/modeling/autoft_hparams_iwildcam.json",
    )
)

# Frozen preregistrations travel with the checkout (reports/ascollab is git-ignored, so the
# layer is conditional: a fresh clone without it still builds, and --prereg then resolves
# only against the checkpoint volume). Seeded onto the volume by _seed_prereg_volume.
PREREG_IMAGE_DIR = "/root/prereg"
_prereg_local = Path("reports/ascollab/prereg")
if _prereg_local.is_dir():
    image = image.add_local_dir(str(_prereg_local), PREREG_IMAGE_DIR)

ENV = {
    "IWILD_DATA_DIR": "/data",
    "IWILD_MODELS_DIR": "/ckpt/models",
    "IWILD_REPORTS_DIR": "/ckpt/reports",
    "TOKENIZERS_PARALLELISM": "false",
}

VOLUMES = {
    "/data": data_volume,
    "/ckpt": ckpt_volume,
}

SECRETS = [modal.Secret.from_name("wandb", environment_name=ENVIRONMENT)]

DAY = 24 * 60 * 60  # modal function timeout cap


def _start_periodic_commits() -> None:
    """Commit mounted volumes periodically so preemption loses only recent progress.

    Best-effort: any SDK drift here must never kill the training job.
    """

    def loop():
        while True:
            time.sleep(COMMIT_INTERVAL_S)
            for name in (DATA_VOLUME_NAME, CKPT_VOLUME_NAME):
                try:
                    modal.Volume.from_name(name, environment_name=ENVIRONMENT).commit()
                    print(f"[volume-commit] {name} committed", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[volume-commit] {name} skipped: {exc}", flush=True)

    threading.Thread(target=loop, daemon=True).start()


def _check_package_data() -> None:
    """Fail fast at job start if the mounted iwild package is missing its data files."""
    import pathlib

    import iwild

    pkg = pathlib.Path(iwild.__file__).parent
    for rel in (
        "modeling/iwildcam_metadata/labels.csv",
        "modeling/autoft_hparams_iwildcam.json",
    ):
        path = pkg / rel
        assert path.exists(), f"missing package data: {path}"


def _seed_prereg_volume() -> None:
    """Copy image-shipped prereg JSONs onto the checkpoint volume, never overwriting.

    cell_train resolves a bare `--prereg` id under $IWILD_REPORTS_DIR/ascollab/prereg/;
    seeding that directory from the image makes the id resolve exactly as it does locally.
    An existing file on the volume is left untouched: a frozen prereg already there wins.
    """
    import shutil

    src = Path(PREREG_IMAGE_DIR)
    if not src.is_dir():
        print("[prereg] no preregistrations shipped in the image; skipping seed", flush=True)
        return
    dst = Path(os.environ.get("IWILD_REPORTS_DIR", "/ckpt/reports")) / "ascollab" / "prereg"
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.json")):
        target = dst / path.name
        if target.exists():
            print(f"[prereg] {target.name} already on the volume; kept (frozen wins)", flush=True)
            continue
        shutil.copy(path, target)
        print(f"[prereg] seeded {target}", flush=True)


def _run_cell_train(args: list[str]) -> None:
    import subprocess
    import sys

    import iwild.modeling.cell_train as cell_train_cli

    _check_package_data()
    cmd = [sys.executable, cell_train_cli.__file__] + args
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


@app.function(
    image=image,
    gpu=_gpu(),
    volumes=VOLUMES,
    env=ENV,
    secrets=SECRETS,
    timeout=DAY,
)
def cell_run(
    lane: str,
    cell: str,
    seed: int,
    lr_mult: float = 1.0,
    prereg: str = "",
    resolution: int | None = None,
    epochs: int | None = None,
    batch_size: int = 16,
    eval_batch_size: int = 64,
    workers: int = 8,
    amp: bool = True,
    smoke: bool = False,
    limit_steps: int = 0,
    resume: bool = True,
    ckpt_minutes: float = 10.0,
    val_every: int = 1,
    lr_search: bool = False,
    probe_eval: bool = True,
    wandb: bool = True,
    locked_eval: bool = False,
    config_hash: str = "",
) -> None:
    """Run one NCS cell training with checkpoints on the loop volume (WP4).

    Thin wrapper over iwild/modeling/cell_train.py — every flag maps 1:1 onto the trainer
    CLI (defaults match it: resolution/epochs come from the lane table / the pinned 12).
    The checkpoint volume is committed on success and on failure; a non-zero trainer exit
    propagates so Modal marks the run failed.
    """
    _start_periodic_commits()
    _seed_prereg_volume()

    args = [
        "--lane",
        lane,
        "--cell",
        cell,
        "--seed",
        str(seed),
        "--lr-mult",
        str(lr_mult),
        "--batch-size",
        str(batch_size),
        "--eval-batch-size",
        str(eval_batch_size),
        "--workers",
        str(workers),
        "--device",
        "cuda" if _gpu() else "cpu",
        "--ckpt-minutes",
        str(ckpt_minutes),
        "--val-every",
        str(val_every),
        "--limit-steps",
        str(limit_steps),
        "--amp" if amp else "--no-amp",
        "--resume" if resume else "--no-resume",
        "--probe-eval" if probe_eval else "--no-probe-eval",
        "--wandb" if wandb else "--no-wandb",
    ]
    if prereg:
        args += ["--prereg", prereg]
    if resolution is not None:
        args += ["--resolution", str(resolution)]
    if epochs is not None:
        args += ["--epochs", str(epochs)]
    if smoke:
        args.append("--smoke")
    if lr_search:
        args.append("--lr-search")
    if locked_eval:
        args.append("--locked-eval")
    if config_hash:
        args += ["--config-hash", config_hash]

    try:
        _run_cell_train(args)
    finally:
        ckpt_volume.commit()


@app.function(image=image, volumes=VOLUMES, env=ENV, secrets=SECRETS, timeout=60 * 60)
def build_slabs(seed: int = 30) -> None:
    """Build + verify the NCS slab manifest on the data volume (one-time loop-lane prep).

    The shared iwildcam-data volume predates WP1, so the loop lane needs slabs.json built
    once at $IWILD_DATA_DIR/interim/loop/slabs.json (seed 30, matching the frozen manifest
    hash recorded in the preregistrations). CPU-only; cell_run refuses to start without it.
    """
    import subprocess
    import sys

    import iwild.loop_manifest as loop_manifest_cli

    _check_package_data()
    for args in (["build", "--seed", str(seed)], ["verify"]):
        cmd = [sys.executable, loop_manifest_cli.__file__] + args
        print("RUN:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    data_volume.commit()
