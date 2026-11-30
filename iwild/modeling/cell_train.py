"""Cell trainer for the NCS loop recipe (build ticket NCS-GAP-2; compendium WP4).

Trains any cell of the factorial (`iwild/modeling/cells.py`) on slab A with the
benchmark-default optimiser read from the pinned WILDS commit (Adam, lr 3e-5 x --lr-mult,
weight_decay 0, batch 16, no scheduler; 12 epochs at 448 px for lane L1, proxy schedule via
--epochs/--resolution), and emits the AWS-contract outputs:

    $IWILD_MODELS_DIR/loop/<lane>/<cell-slug>/s<seed>/
    ├── run_record.json              # the 19-field run record (assertion A4)
    ├── epoch_ckpt/{last.pt,best.pt} # atomic checkpoints; progress.json; spot-resume
    ├── logits/{v_dev,v_cal,b_gate}.npz      # fp16 logits + y + camera + filename + sequence
    ├── features/{probe_fit,probe_holdout,v_dev}.npz  # pooled pre-logit features
    ├── eval_input.npz               # the exact iwild.eval `run` input schema
    └── results_bundle/              # falsify_eval.eval_run + write_bundle output

Protocol assertions wired in code (compendium Section 9 X0 card): A1/A2 re-verified against
metadata.csv at start via iwild/loop_manifest (the smoke path relaxes only the slab-SIZE
checks, never disjointness/sequence purity); A3 (slab T is never opened; --locked-eval is
gated on the frozen prereg hash and the X8 retrain itself is out of scope here); A4 (the run
record carries every required field before exit 0); A5/A6/A8 re-asserted on the built model
at job start; A9 (params/GMACs within 2% of the compendium Section 6 table); A10 (the three
logits npz files exist, row counts match the splits, and a reload-and-rescore matches); A11
(IWILD_ATTEMPTS_PATH, when set, must show one instance type across attempts).

AWS contract (aws_setup_runbook.md Phase H): reads/writes only under IWILD_DATA_DIR /
IWILD_MODELS_DIR / IWILD_REPORTS_DIR (iwild.config resolves them); resumes from the latest
checkpoint on start; checkpoints are atomic (.tmp then os.replace) and written at least every
--ckpt-minutes; exit 0 only on success; IWILD_RUN_ID / IWILD_S3_RUN are honoured when present
(no-op locally).

Run from the repo root:
    python iwild/modeling/cell_train.py --lane L1 --cell A --seed 0 --resolution 448 \
        --workers 8 --lr-mult 1.0 --prereg prereg_X0_L1
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import typer
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.flop_counter import FlopCounterMode
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm

from iwild import loop_manifest
from iwild.config import (
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PROJ_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
)
from iwild.data.build_boxes import read_parquet, read_parquet_metadata, sha256_file
from iwild.eval import falsify_eval as fe
from iwild.modeling import cells, loopkit

app = typer.Typer()

DEFAULT_METADATA = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"
DEFAULT_IMAGES = RAW_DATA_DIR / "iwildcam_v2.0"
DEFAULT_SLABS = INTERIM_DATA_DIR / "loop" / "slabs.json"
DEFAULT_CROP_INDEX = INTERIM_DATA_DIR / "loop" / "crop_index.parquet"
CAMERA_COL = loop_manifest.CAMERA_COL
CKPT_VERSION = "cell_train/v1"
CROP_JITTER = 0.05  # +-5% of box size per coordinate (crop-as-augmentation; deviation log 11-30)


# ----------------------------------------------------------------------------- small helpers
def _atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def _atomic_save_pt(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJ_ROOT, capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception as exc:  # git archive exports on AWS have no .git
        logger.warning(f"git sha unavailable ({exc}); falling back to IWILD_GIT_SHA")
    return os.environ.get("IWILD_GIT_SHA", "unknown")


def _check_attempts() -> Optional[str]:
    """A11: every attempt of this run must show one pinned instance type (v9 assertion A11).

    The attempts file is written by the AWS bootstrap (one line per attempt:
    `<date> <instance-id> <instance-type> <az>`). Absent locally -> skip gracefully.
    """
    raw = os.environ.get("IWILD_ATTEMPTS_PATH")
    if not raw:
        logger.info("A11: IWILD_ATTEMPTS_PATH not set; skipping instance-type check (local run)")
        return None
    path = Path(raw)
    if not path.exists():
        logger.warning(f"A11: attempts file {path} not found; skipping instance-type check")
        return None
    types = set()
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            types.add(parts[2])
    assert len(types) <= 1, f"A11: mixed instance types across attempts: {sorted(types)}"
    instance_type = next(iter(types), None)
    logger.info(f"A11: single instance type across attempts: {instance_type}")
    return instance_type


def _load_prereg(prereg_id: str, lane: str, manifest_sha: str):
    """Resolve the preregistration JSON and enforce the A4 manifest-hash chain."""
    if not prereg_id:
        logger.warning("no --prereg given; the A4 prereg chain is incomplete for this run")
        return "", None, None
    path = Path(prereg_id)
    if not path.is_file():
        path = REPORTS_DIR / "ascollab" / "prereg" / f"{prereg_id}.json"
    if not path.is_file():
        logger.error(f"preregistration not found: {prereg_id} (looked under {path})")
        raise typer.Exit(code=1)
    data = json.loads(path.read_text())
    if data.get("lane") and data["lane"] != lane:
        logger.error(f"prereg lane {data['lane']!r} != --lane {lane!r}")
        raise typer.Exit(code=1)
    frozen = data.get("manifest_sha256") or ""
    if frozen and frozen != manifest_sha:
        logger.error(
            f"manifest hash mismatch with prereg: run {manifest_sha[:12]} vs prereg "
            f"{frozen[:12]} — the slab manifest changed after freezing; stop (A4)"
        )
        raise typer.Exit(code=1)
    if not frozen:
        logger.warning("prereg manifest_sha256 is not frozen yet; recording the actual hash")
    return prereg_id, data, path


# ----------------------------------------------------------------------------- protocol gates
def _verify_manifest(metadata: pd.DataFrame, payload: dict, smoke: bool) -> str:
    """Re-verify A1/A2 at job start; returns the manifest sha256 (A4).

    The full check (incl. the 194/24/25/16/16/48 sizes) is loop_manifest.assert_protocol.
    --smoke runs on synthetic mini-metadata where only the sizes cannot hold; disjointness,
    sequence purity and the hash are always enforced.
    """
    if not smoke:
        loop_manifest.assert_protocol(metadata, payload)
        return payload["sha256"]
    assert payload["sha256"] == loop_manifest.manifest_hash(payload), "manifest hash mismatch"
    slabs = payload["slabs"]
    names = list(slabs)
    for a, b in itertools.combinations(names, 2):
        assert not (set(slabs[a]) & set(slabs[b])), f"A1(smoke): cameras shared by {a} and {b}"
    assigned = metadata[metadata["split"].isin(["train", "val", "test"])].copy()
    cam_to_slab = {c: s for s, cams in slabs.items() for c in cams}
    assigned["slab"] = assigned[CAMERA_COL].map(cam_to_slab)
    assert assigned["slab"].notna().all(), "A1(smoke): image from an unassigned camera"
    seq_col = next((c for c in loop_manifest.SEQUENCE_COLS if c in assigned.columns), None)
    if seq_col is not None:
        per_seq = assigned.groupby(seq_col)["slab"].nunique()
        assert (per_seq == 1).all(), f"A2(smoke): {(per_seq > 1).sum()} sequences cross slabs"
    logger.warning("SMOKE: slab-size assertions relaxed; disjointness/sequence purity enforced")
    return payload["sha256"]


def _assert_no_t(frame: pd.DataFrame, t_cams: set, name: str) -> None:
    """A3: slab T is locked; no loader may ever surface a T camera."""
    bad = set(frame[CAMERA_COL].unique()) & t_cams
    assert not bad, f"A3 violated: slab-T cameras {sorted(bad)} reached the {name} loader"


def _slab_frames(metadata: pd.DataFrame, payload: dict):
    """Build the train/eval frames from slab membership; assert A3 and camera-disjointness."""
    slabs = payload["slabs"]
    t_cams = set(slabs["T"])
    by_camera = metadata[metadata["split"].isin(["train", "val"])].copy()
    by_camera["slab"] = by_camera[CAMERA_COL].map({c: s for s, cs in slabs.items() for c in cs})

    def _take(slab: str) -> pd.DataFrame:
        frame = by_camera[by_camera["slab"] == slab].reset_index(drop=True)
        _assert_no_t(frame, t_cams, slab)
        return frame

    frames = {s: _take(s) for s in ("A", "V_dev", "V_cal", "B_gate")}
    train_cams = set(frames["A"][CAMERA_COL].unique())
    for name in ("V_dev", "V_cal", "B_gate"):
        overlap = train_cams & set(frames[name][CAMERA_COL].unique())
        assert not overlap, f"camera leakage: slab A shares {sorted(overlap)} with {name}"
    counts = {k: (len(v), v[CAMERA_COL].nunique()) for k, v in frames.items()}
    logger.info(f"slab frames (images, cameras): {counts}; slab T never loaded (A3)")
    return frames


def _sequence_disjoint_halves(frame: pd.DataFrame, seed: int = cells.PROBE_SPLIT_SEED):
    """Split slab A into probe-fit / probe-holdout by SEQUENCE (unseen images, same cameras).

    The split is seeded once for the whole program (PROBE_SPLIT_SEED) so every run's probe
    numbers are comparable; it is recorded in features/probe_split.json.
    """
    seq_col = next((c for c in loop_manifest.SEQUENCE_COLS if c in frame.columns), None)
    assert seq_col is not None, "probe split needs a sequence column in metadata.csv"
    # Stratify by camera: halve each camera's sequences so both halves cover every
    # multi-sequence slab-A camera (a global halving can strand a low-sequence camera
    # in one half). Singleton-sequence cameras go to fit only — they cannot be
    # sequence-disjoint in both halves.
    rng = np.random.default_rng(seed)
    fit_seqs = set()
    for _, grp in frame.groupby(CAMERA_COL):
        cam_seqs = np.array(sorted(grp[seq_col].unique()))
        if len(cam_seqs) == 1:
            fit_seqs.add(cam_seqs[0])
            continue
        perm = rng.permutation(len(cam_seqs))
        fit_seqs.update(cam_seqs[perm[: len(cam_seqs) // 2]].tolist())
    is_fit = frame[seq_col].isin(fit_seqs).to_numpy()
    fit = frame[is_fit].reset_index(drop=True)
    holdout = frame[~is_fit].reset_index(drop=True)
    assert not (set(fit[seq_col]) & set(holdout[seq_col])), "probe split leaks a sequence"
    fit_cams, hold_cams = set(fit[CAMERA_COL].unique()), set(holdout[CAMERA_COL].unique())
    all_cams = set(frame[CAMERA_COL].unique())
    multi_cams = set(frame.groupby(CAMERA_COL)[seq_col].nunique().loc[lambda s: s >= 2].index)
    assert (
        fit_cams == all_cams
    ), f"probe fit must cover all slab-A cameras (fit {len(fit_cams)} of {len(all_cams)})"
    assert hold_cams == multi_cams, (
        "probe holdout must cover every multi-sequence slab-A camera "
        f"(holdout {len(hold_cams)}, expected {len(multi_cams)}; "
        "singleton-sequence cameras are fit-only)"
    )
    return fit, holdout, seq_col


def _log_prior(frame_a: pd.DataFrame, n_classes: int) -> np.ndarray:
    """log of slab-A class frequencies (the C in 'after C'); zero counts floored at 0.5."""
    counts = np.bincount(frame_a["y"].to_numpy(), minlength=n_classes).astype(np.float64)
    n_absent = int((counts == 0).sum())
    if n_absent:
        logger.warning(f"{n_absent} classes have 0 slab-A images; log_prior floored at 0.5 count")
    freq = counts / counts.sum()
    return np.log(np.maximum(freq, 0.5 / counts.sum()))


# ----------------------------------------------------------------------------- data
class SlabDataset(Dataset):
    """Images of one slab frame at the pinned 'image_base' geometry.

    The pinned transform is Resize((res, res)) -> ToTensor -> ImageNet-normalize (no crop, no
    flip; iWildCam has no original_resolution so the conditional CenterCrop never fires).
    Normalization happens on-device in the train/eval loops so module-A photometric operators
    can act on the [0,1] tensor first. All images live under <root>/train/ (pinned WILDS
    iwildcam_dataset.py::get_input).

    Crop-as-augmentation (WP0.5 continuation): when ``crop_lookup`` is given (train-time only),
    frames present in it are cropped to their padded detector box — with light per-epoch jitter —
    before the pinned resize; frames absent from it (decision ``full``) pass through untouched.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        images_root: Path,
        resolution: int,
        crop_lookup: dict | None = None,
        crop_jitter: float = 0.0,
        base_seed: int = 0,
    ):
        self.frame = frame.reset_index(drop=True)
        self.images_root = Path(images_root)
        self.resize = transforms.Resize((resolution, resolution))
        self.crop_lookup = crop_lookup
        self.crop_jitter = crop_jitter
        self.base_seed = base_seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Advance the jitter RNG epoch (called by the trainer before each epoch's loader)."""
        self._epoch = epoch

    def _crop_box(self, filename: str, idx: int, width: int, height: int):
        """Pixel box (left, upper, right, lower) for this frame, or None for pass-through."""
        box = self.crop_lookup.get(filename)
        if box is None:
            return None
        x1, y1, x2, y2 = box
        if self.crop_jitter > 0:
            rng = random.Random(self.base_seed * 1_000_003 + self._epoch * 10_007 + idx)
            w, h = x2 - x1, y2 - y1
            jx, jy = self.crop_jitter * w, self.crop_jitter * h
            cand = (
                min(max(0.0, x1 + rng.uniform(-jx, jx)), 1.0),
                min(max(0.0, y1 + rng.uniform(-jy, jy)), 1.0),
                min(max(0.0, x2 + rng.uniform(-jx, jx)), 1.0),
                min(max(0.0, y2 + rng.uniform(-jy, jy)), 1.0),
            )
            if cand[2] - cand[0] >= 0.5 * w and cand[3] - cand[1] >= 0.5 * h:
                x1, y1, x2, y2 = cand
        left, upper = int(x1 * width), int(y1 * height)
        right = max(left + 1, int(x2 * width))
        lower = max(upper + 1, int(y2 * height))
        return (left, upper, right, lower)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        img = Image.open(self.images_root / "train" / row["filename"]).convert("RGB")
        if self.crop_lookup is not None:
            box = self._crop_box(row["filename"], idx, *img.size)
            if box is not None:
                img = img.crop(box)
        x = TF.to_tensor(self.resize(img))  # [0,1] float CHW
        return x, int(row["y"])


# ----------------------------------------------------------------------------- train / eval
def _train_step(adapter, spec: cells.CellSpec, x, y, optimizer, amp: bool, device) -> tuple:
    """One optimizer step: deep-supervised CE (weight 1/T per iterate) + lambda_R * R."""
    x = x.to(device, non_blocking=True).float()
    y = y.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        x_ce = cells.module_a_view(x) if spec.augment else x
        feats = cells.iterate_features(adapter, cells.normalize(x_ce), spec.T)
        logits_list = cells.iterate_logits(adapter, feats, spec)
        ce = sum(F.cross_entropy(logits, y) for logits in logits_list) / len(logits_list)
        loss = ce
        if spec.restore:
            if spec.augment:
                with torch.no_grad():
                    target = adapter.tap(cells.normalize(x))  # clean-view tap, stop-grad
            else:
                target = feats[0].detach()  # CE view IS the clean view; reuse its tap
            if spec.placebo and not spec.augment:
                zs = feats  # placebo degraded view IS the CE view; same compute, trivial loss
            else:
                xd = x if spec.placebo else cells.degraded_view(x)
                zs = cells.iterate_features(adapter, cells.normalize(xd), spec.T)
            loss = loss + cells.LAMBDA_R * loopkit.restore_loss(zs, target)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(ce.detach().float()), float(loss.detach().float())


@torch.no_grad()
def _predict_split(
    adapter,
    spec: cells.CellSpec,
    frame: pd.DataFrame,
    images_root: Path,
    resolution: int,
    batch_size: int,
    workers: int,
    device,
    desc: str,
) -> tuple:
    """fp32 inference over one split: last-iterate logits + pooled pre-logit features."""
    loader = DataLoader(
        SlabDataset(frame, images_root, resolution),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )
    logits_all, feat_all = [], []
    for x, _y in tqdm(loader, desc=desc):
        logits, feat = cells.last_iterate(adapter, cells.normalize(x.to(device).float()), spec.T)
        logits_all.append(logits.float().cpu())
        feat_all.append(feat.float().cpu())
    return torch.cat(logits_all).numpy(), torch.cat(feat_all).numpy()


def _raw_macro_f1(logits: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    return fe.macro_f1(y, logits.argmax(axis=1), n_classes)


# ----------------------------------------------------------------------------- main command
@app.command()
def main(
    lane: str = typer.Option(..., "--lane", help="backbone lane: L1 | L2 | L3"),
    cell: str = typer.Option(..., "--cell", help="cell string, e.g. A, A+L, A+L+R, U+R+A"),
    seed: int = typer.Option(..., "--seed"),
    lr_mult: float = typer.Option(1.0, "--lr-mult", help="x the pinned 3e-5 Adam default"),
    prereg: str = typer.Option(
        "", "--prereg", help="prereg id (resolved under reports/ascollab/prereg/) or JSON path"
    ),
    resolution: Optional[int] = typer.Option(None, "--resolution", help="default: lane table"),
    epochs: Optional[int] = typer.Option(None, "--epochs", help="default: 12 (pinned)"),
    batch_size: int = typer.Option(cells.BATCH_SIZE, "--batch-size"),
    eval_batch_size: int = typer.Option(64, "--eval-batch-size"),
    workers: int = typer.Option(8, "--workers"),
    device: str = typer.Option("cuda", "--device", help="cuda | cpu"),
    pretrained: bool = typer.Option(True, "--pretrained/--no-pretrained"),
    amp: bool = typer.Option(True, "--amp/--no-amp", help="bf16 autocast (CUDA only)"),
    smoke: bool = typer.Option(False, "--smoke", help="relax slab-SIZE asserts only; recorded"),
    limit_steps: int = typer.Option(0, "--limit-steps", help="cap train batches/epoch; 0 = off"),
    resume: bool = typer.Option(True, "--resume/--no-resume"),
    ckpt_minutes: float = typer.Option(10.0, "--ckpt-minutes", help="mid-epoch ckpt cadence"),
    val_every: int = typer.Option(1, "--val-every", help="epochs between V-dev best.pt evals"),
    lr_search: bool = typer.Option(False, "--lr-search", help="X0 lr trial: hours -> search"),
    probe_eval: bool = typer.Option(True, "--probe-eval/--no-probe-eval"),
    wandb_on: bool = typer.Option(True, "--wandb/--no-wandb", help="W&B logging (if key set)"),
    locked_eval: bool = typer.Option(False, "--locked-eval", help="A3 gate for touching T (X8)"),
    config_hash: str = typer.Option("", "--config-hash", help="frozen prereg hash for A3"),
    metadata_path: Path = typer.Option(DEFAULT_METADATA, "--metadata-path"),
    images_root: Path = typer.Option(DEFAULT_IMAGES, "--images-root"),
    slabs_path: Path = typer.Option(DEFAULT_SLABS, "--slabs-path"),
    crop_aug: bool = typer.Option(
        False, "--crop-aug", help="module-A detector-crop augmentation from the staged crop index"
    ),
    crop_index_path: Path = typer.Option(DEFAULT_CROP_INDEX, "--crop-index"),
):
    """Train one NCS recipe cell and emit the run record, logits, features and eval bundle."""
    t_start = time.monotonic()
    spec = cells.parse_cell(cell)
    if lane not in cells.LANES:
        logger.error(f"unknown lane {lane!r} (have {sorted(cells.LANES)})")
        raise typer.Exit(code=1)
    lane_spec = cells.LANES[lane]
    resolution = resolution or lane_spec.resolution
    epochs = cells.EPOCHS_FULL if epochs is None else epochs

    if device == "cuda" and not torch.cuda.is_available():
        logger.error("CUDA requested but not available; pass --device cpu for CPU runs")
        raise typer.Exit(code=1)
    dev = torch.device(device)
    amp = amp and dev.type == "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)

    run_id = f"{lane}-{spec.slug}-s{seed}"
    aws_run_id = os.environ.get("IWILD_RUN_ID", "")
    s3_run = os.environ.get("IWILD_S3_RUN", "")
    if aws_run_id:
        logger.info(f"AWS run id: {aws_run_id} (s3: {s3_run or 'n/a'})")
        if aws_run_id != run_id:
            logger.warning(f"IWILD_RUN_ID {aws_run_id!r} != derived {run_id!r}; using the env id")
            run_id = aws_run_id
    instance_type = _check_attempts()

    # ---- protocol inputs: metadata + slab manifest (A1/A2 re-verified, A4 hash chain)
    if not metadata_path.exists():
        logger.error(f"metadata.csv not found at {metadata_path}")
        raise typer.Exit(code=1)
    if not slabs_path.exists():
        logger.error(f"slabs.json not found at {slabs_path}; run iwild/loop_manifest.py build")
        raise typer.Exit(code=1)
    metadata = pd.read_csv(metadata_path)
    payload = json.loads(slabs_path.read_text())
    manifest_sha = _verify_manifest(metadata, payload, smoke)
    logger.info(f"manifest sha256 {manifest_sha[:12]} verified against metadata (A1/A2)")
    prereg_id, _, prereg_path = _load_prereg(prereg, lane, manifest_sha)
    if locked_eval:
        # A3: T stays locked unless the presented hash equals the frozen prereg hash. The X8
        # promotion retrain itself (all 243 cameras) is a separate card, not NCS-GAP-2.
        digest = hashlib.sha256(prereg_path.read_bytes()).hexdigest() if prereg_path else ""
        if not config_hash or config_hash != digest:
            logger.error("A3: --locked-eval requires --config-hash == sha256 of the frozen prereg")
            raise typer.Exit(code=1)
        raise NotImplementedError(
            "A3: locked-eval (X8 promotion retrain on all 243 cameras) is out of scope for "
            "NCS-GAP-2; this build never opens slab T"
        )
    frames = _slab_frames(metadata, payload)
    frame_a = frames["A"]
    log_prior = _log_prior(frame_a, cells.N_CLASSES)
    probe_fit, probe_holdout, seq_col = _sequence_disjoint_halves(frame_a)
    logger.info(
        f"probe split (seed {cells.PROBE_SPLIT_SEED}, col {seq_col}): "
        f"fit {len(probe_fit)} / holdout {len(probe_holdout)} images, sequence-disjoint"
    )

    # ---- model + structural assertions on the real weights (A5/A6/A8 at start, A9 counts)
    model, adapter = cells.build_cell(lane, spec, pretrained=pretrained)
    model.to(dev)
    adapter.to(dev)
    checks = cells.structural_checks(model, adapter, spec, dev, resolution)
    logger.info(f"structural checks green: {checks}")
    n_params = sum(p.numel() for p in adapter.parameters())
    n_trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    exp_params = lane_spec.base_params_m * 1e6
    assert abs(n_params - adapter.loop_param_count() - exp_params) / exp_params < 0.02, (
        f"A9: base params {(n_params - adapter.loop_param_count()) / 1e6:.2f}M vs compendium "
        f"Section 6 table {lane_spec.base_params_m}M (>2% off)"
    )
    if spec.loop != "none":
        # the Section 6 table lists the per-block size (tied) and untied-x4 = 4 blocks
        exp_block = lane_spec.loop_block_params_m * len(adapter.blocks) * 1e6
        n_block = adapter.loop_param_count()
        assert (
            abs(n_block - exp_block) / exp_block < 0.02
        ), f"A9: loop blocks {n_block / 1e6:.2f}M vs table {exp_block / 1e6:.2f}M"
    x_probe = torch.randn(1, 3, resolution, resolution, device=dev)
    with FlopCounterMode(display=False) as fc_base, torch.no_grad():
        model(x_probe)
    gmacs_base = fc_base.get_total_flops() / 2 / 1e9
    if resolution in lane_spec.base_gmacs:
        exp_g = lane_spec.base_gmacs[resolution]
        assert (
            abs(gmacs_base - exp_g) / exp_g < 0.02
        ), f"A9: base GMACs {gmacs_base:.2f} at {resolution}px vs table {exp_g} (>2% off)"
    with FlopCounterMode(display=False) as fc_cell, torch.no_grad():
        adapter(x_probe, T=spec.T)
    gmacs_cell = fc_cell.get_total_flops() / 2 / 1e9
    logger.info(
        f"A9: params {n_params / 1e6:.2f}M ({n_trainable / 1e6:.2f}M trainable); "
        f"GMACs/img base {gmacs_base:.2f}, cell {gmacs_cell:.2f} at {resolution}px"
    )

    # ---- output tree (everything under IWILD_MODELS_DIR / IWILD_REPORTS_DIR)
    # crop-aug runs get their own subtree: same cell/seed as a full-frame run must never
    # share a checkpoint dir (resume would mix modes)
    run_slug = f"{spec.slug}-cropaug" if crop_aug else spec.slug
    run_dir = MODELS_DIR / "loop" / lane / run_slug / f"s{seed}"
    ckpt_dir = run_dir / "epoch_ckpt"
    logits_dir = run_dir / "logits"
    feats_dir = run_dir / "features"
    bundle_dir = run_dir / "results_bundle"
    for d in (ckpt_dir, logits_dir, feats_dir, bundle_dir):
        d.mkdir(parents=True, exist_ok=True)
    last_pt, best_pt = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    progress_path = ckpt_dir / "progress.json"

    # ---- optimiser: the pinned benchmark default; lr = 3e-5 x --lr-mult, no scheduler
    lr = cells.LR_DEFAULT * lr_mult
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, weight_decay=cells.WEIGHT_DECAY)
    logger.info(
        f"cell {spec.name} (loop={spec.loop} T={spec.T} restore={spec.restore} "
        f"placebo={spec.placebo} augment={spec.augment}); Adam lr={lr:.2e} wd=0, "
        f"batch {batch_size}, {epochs} epochs @ {resolution}px, no scheduler"
    )

    # ---- resume (AWS contract 2): continue from the latest checkpoint if one exists
    start_epoch, skip_batches, best_metric, train_seconds = 0, 0, float("-inf"), 0.0
    if resume and last_pt.exists():
        state = torch.load(last_pt, map_location="cpu", weights_only=False)
        adapter.load_state_dict(state["model"])
        adapter.to(dev)
        optimizer.load_state_dict(state["optimizer"])
        for opt_state in optimizer.state.values():
            for key, value in opt_state.items():
                if torch.is_tensor(value):
                    opt_state[key] = value.to(dev)
        start_epoch, skip_batches = int(state["epoch"]), int(state["batch_idx"])
        best_metric = float(state["best_metric"])
        train_seconds = float(state.get("train_seconds", 0.0))
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        logger.info(
            f"resuming from {last_pt}: epoch {start_epoch}, batch {skip_batches}, "
            f"best V-dev raw F1 {best_metric:.4f}, {train_seconds / 3600:.2f} h banked"
        )
    elif last_pt.exists():
        logger.warning("--no-resume: ignoring the existing checkpoint and starting over")

    # ---- training loop
    crop_lookup, crop_meta, crop_uptake = None, {}, 0.0
    if crop_aug:
        assert crop_index_path.exists(), (
            f"--crop-aug needs the staged crop index at {crop_index_path} "
            "(build it with python -m iwild.data.build_crop_index)"
        )
        index = read_parquet(crop_index_path)
        crop_meta = read_parquet_metadata(crop_index_path)
        assert (
            crop_meta.get("schema_version") == "crop_index/v1"
        ), f"unexpected crop index schema {crop_meta.get('schema_version')!r}"
        missing = set(frame_a["filename"]) - set(index["filename"])
        assert (
            not missing
        ), f"crop index misses {len(missing)} slab-A frames (e.g. {sorted(missing)[:3]})"
        crop_rows = index[index["decision"] == "crop"]
        crop_lookup = {
            r.filename: (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
            for r in crop_rows.itertuples()
        }
        crop_uptake = float(frame_a["filename"].isin(set(crop_rows["filename"])).mean())
        logger.info(
            f"--crop-aug: {len(crop_lookup)} crop rows staged; slab-A uptake {crop_uptake:.3f}; "
            f"pad {crop_meta.get('pad_frac')}, rules {crop_meta.get('rules_version')}, "
            f"jitter +-{CROP_JITTER}"
        )
    train_ds = SlabDataset(
        frame_a,
        images_root,
        resolution,
        crop_lookup=crop_lookup,
        crop_jitter=CROP_JITTER if crop_aug else 0.0,
        base_seed=seed,
    )
    n_train = len(train_ds)
    batches_per_epoch = int(np.ceil(n_train / batch_size))
    if limit_steps:
        batches_per_epoch = min(batches_per_epoch, limit_steps)
        logger.warning(f"--limit-steps {limit_steps}: epochs are capped (smoke/timing only)")
    labeled_images = n_train
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    wb = (
        _init_wandb(lane, spec, seed, prereg_id, lane_spec.track_tag, run_id) if wandb_on else None
    )
    train_t0 = time.monotonic()
    last_ckpt = time.monotonic()

    def _save_last(epoch: int, batch_idx: int) -> None:
        _atomic_save_pt(
            last_pt,
            {
                "version": CKPT_VERSION,
                "model": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "batch_idx": batch_idx,
                "best_metric": best_metric,
                "train_seconds": train_seconds + (time.monotonic() - train_t0),
                "torch_rng": torch.get_rng_state(),
                "lane": lane,
                "cell": spec.name,
                "seed": seed,
            },
        )

    for epoch in range(start_epoch, epochs):
        train_ds.set_epoch(epoch)  # advances the crop-jitter RNG (no-op without --crop-aug)
        gen = torch.Generator().manual_seed(seed * 100003 + epoch)
        perm = torch.randperm(n_train, generator=gen).tolist()
        skip_n = skip_batches * batch_size
        stop_n = skip_n + limit_steps * batch_size if limit_steps else None
        loader = DataLoader(
            Subset(train_ds, perm[skip_n:stop_n]),
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=(dev.type == "cuda"),
        )
        adapter.train()
        ce_sum, loss_sum, n_seen = 0.0, 0.0, 0
        pbar = tqdm(
            loader,
            desc=f"epoch {epoch + 1}/{epochs}",
            initial=skip_batches,
            total=batches_per_epoch,
        )
        for bi, (x, y) in enumerate(pbar):
            ce_v, loss_v = _train_step(adapter, spec, x, y, optimizer, amp, dev)
            ce_sum += ce_v
            loss_sum += loss_v
            n_seen += 1
            done = skip_batches + bi + 1
            pbar.set_postfix(ce=f"{ce_sum / n_seen:.4f}", loss=f"{loss_sum / n_seen:.4f}")
            if time.monotonic() - last_ckpt > ckpt_minutes * 60 and done < batches_per_epoch:
                _save_last(epoch, done)  # mid-epoch: resume re-enters at batch `done`
                last_ckpt = time.monotonic()
                logger.info(f"mid-epoch checkpoint at epoch {epoch} batch {done}")
        skip_batches = 0
        train_seconds += time.monotonic() - train_t0
        train_t0 = time.monotonic()
        if (epoch + 1) % val_every == 0 or epoch == epochs - 1:
            logits_vd, _ = _predict_split(
                adapter,
                spec,
                frames["V_dev"],
                images_root,
                resolution,
                eval_batch_size,
                workers,
                dev,
                f"V-dev raw F1 @ epoch {epoch + 1}",
            )
            raw_f1 = _raw_macro_f1(
                logits_vd.astype(np.float16), frames["V_dev"]["y"].to_numpy(), cells.N_CLASSES
            )
            logger.info(f"epoch {epoch + 1}: V-dev raw macro-F1 {raw_f1:.4f}")
            if wb:
                _wandb_log(
                    wb,
                    {
                        "epoch": epoch + 1,
                        "train/ce": ce_sum / max(n_seen, 1),
                        "train/loss": loss_sum / max(n_seen, 1),
                        "vdev/macro_f1_raw": raw_f1,
                    },
                )
            if raw_f1 > best_metric:
                best_metric = raw_f1
                _atomic_save_pt(
                    best_pt,
                    {
                        "model": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                        "epoch": epoch,
                        "vdev_raw_macro_f1": best_metric,
                    },
                )
        _save_last(epoch + 1, 0)
        _atomic_write_json(
            progress_path,
            {
                "completed_epoch": epoch,
                "next_epoch": epoch + 1,
                "next_batch_idx": 0,
                "best_metric": best_metric,
                "train_seconds": train_seconds,
                "epochs": epochs,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
    train_seconds += time.monotonic() - train_t0
    logger.success(f"training done: {epochs} epochs, {train_seconds / 3600:.3f} h wall")

    # ---- final outputs from the FINAL model (no epoch selection: the protocol trains a
    # fixed schedule; best.pt is bookkeeping only)
    adapter.eval()
    split_arrays = {}
    for name, frame in (
        ("v_dev", frames["V_dev"]),
        ("v_cal", frames["V_cal"]),
        ("b_gate", frames["B_gate"]),
    ):
        logits, _feat = _predict_split(
            adapter,
            spec,
            frame,
            images_root,
            resolution,
            eval_batch_size,
            workers,
            dev,
            f"logits {name}",
        )
        logits16 = logits.astype(np.float16)
        split_arrays[name] = (logits16, frame)
        _atomic_savez(
            logits_dir / f"{name}.npz",
            logits=logits16,
            y=frame["y"].to_numpy(dtype=np.int64),
            camera=frame[CAMERA_COL].to_numpy(dtype=np.int64),
            filename=frame["filename"].to_numpy(dtype=str),
            sequence=frame[seq_col].to_numpy(),
        )
    feat_arrays = {}
    for name, frame in (
        ("probe_fit", probe_fit),
        ("probe_holdout", probe_holdout),
        ("v_dev", frames["V_dev"]),
    ):
        _logits, feats = _predict_split(
            adapter,
            spec,
            frame,
            images_root,
            resolution,
            eval_batch_size,
            workers,
            dev,
            f"features {name}",
        )
        feat_arrays[name] = (feats, frame)
        _atomic_savez(
            feats_dir / f"{name}.npz",
            feat=feats.astype(np.float16),
            y=frame["y"].to_numpy(dtype=np.int64),
            camera=frame[CAMERA_COL].to_numpy(dtype=np.int64),
            filename=frame["filename"].to_numpy(dtype=str),
            sequence=frame[seq_col].to_numpy(),
        )
    _atomic_write_json(
        feats_dir / "probe_split.json",
        {
            "seed": cells.PROBE_SPLIT_SEED,
            "sequence_col": seq_col,
            "n_fit_images": len(probe_fit),
            "n_holdout_images": len(probe_holdout),
            "fit_cameras": int(probe_fit[CAMERA_COL].nunique()),
            "holdout_cameras": int(probe_holdout[CAMERA_COL].nunique()),
        },
    )

    # ---- A10: the three logits files exist, row counts match, reload-and-rescore matches
    for name in ("v_dev", "v_cal", "b_gate"):
        path = logits_dir / f"{name}.npz"
        assert path.exists(), f"A10: missing {path}"
        logits16, frame = split_arrays[name]
        with np.load(path) as reloaded:
            assert reloaded["logits"].shape == (
                len(frame),
                cells.N_CLASSES,
            ), f"A10: {name} rows {reloaded['logits'].shape} != split size {len(frame)}"
            rescore = _raw_macro_f1(reloaded["logits"], reloaded["y"], cells.N_CLASSES)
        assert rescore == _raw_macro_f1(
            logits16, frame["y"].to_numpy(), cells.N_CLASSES
        ), f"A10: reload-and-rescore mismatch on {name}"
    logger.info("A10: logits npz files present, row counts match, reload-rescore identical")

    # ---- eval bundle: the trainer does not implement its own scorer (falsify_eval.eval_run)
    eval_input = {
        "logits_vdev": split_arrays["v_dev"][0],
        "y_vdev": frames["V_dev"]["y"].to_numpy(dtype=np.int64),
        "cam_vdev": frames["V_dev"][CAMERA_COL].to_numpy(dtype=np.int64),
        "logits_vcal": split_arrays["v_cal"][0],
        "y_vcal": frames["V_cal"]["y"].to_numpy(dtype=np.int64),
        "cam_vcal": frames["V_cal"][CAMERA_COL].to_numpy(dtype=np.int64),
        "log_prior": log_prior,
        "feat_vdev": feat_arrays["v_dev"][0],  # float32: RankMe's SVD rejects fp16
    }
    if probe_eval:
        eval_input.update(
            feat_probe_fit=feat_arrays["probe_fit"][0],
            cam_probe_fit=probe_fit[CAMERA_COL].to_numpy(dtype=np.int64),
            feat_probe_eval=feat_arrays["probe_holdout"][0],
            cam_probe_eval=probe_holdout[CAMERA_COL].to_numpy(dtype=np.int64),
        )
    else:
        logger.warning("--no-probe-eval: camera-ID probe skipped in this run's bundle")
    _atomic_savez(run_dir / "eval_input.npz", **eval_input)
    res, per_sample = fe.eval_run(
        lane,
        spec.name,
        seed,
        logits_vdev=eval_input["logits_vdev"].astype(np.float32),
        y_vdev=eval_input["y_vdev"],
        cam_vdev=eval_input["cam_vdev"],
        logits_vcal=eval_input["logits_vcal"].astype(np.float32),
        y_vcal=eval_input["y_vcal"],
        cam_vcal=eval_input["cam_vcal"],
        log_prior=log_prior,
        n_classes=cells.N_CLASSES,
        feat_probe_fit=eval_input.get("feat_probe_fit"),
        cam_probe_fit=eval_input.get("cam_probe_fit"),
        feat_probe_eval=eval_input.get("feat_probe_eval"),
        cam_probe_eval=eval_input.get("cam_probe_eval"),
        feat_vdev=eval_input["feat_vdev"],
    )
    bundle = fe.write_bundle(bundle_dir, res, per_sample)
    logger.success(
        f"eval bundle: tau={res.tau} v_dev F1={res.v_dev_macro_f1_after_C:.4f} "
        f"v_cal F1={res.v_cal_macro_f1_after_C:.4f} probe={res.probe_acc:.4f} "
        f"(chance {res.probe_chance:.4f}) rankme={res.rankme:.1f}"
    )

    # ---- run record (A4): all 19 schema fields must be present before exit 0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
    wall_hours = train_seconds / 3600
    record = {
        "lane": lane,
        "cell": spec.name,
        "seed": seed,
        "track_tag": lane_spec.track_tag,
        "prereg_id": prereg_id,
        "manifest_sha256": manifest_sha,
        "git_sha": _git_sha(),
        "proxy_schedule": {"epochs": epochs, "resolution": resolution},
        "lr_multiplier": lr_mult,
        "train_gpu_hours": wall_hours,
        "search_gpu_hours": wall_hours if lr_search else 0.0,
        "params_total": int(n_params),
        "params_trainable": int(n_trainable),
        "gmacs_per_image": gmacs_cell,
        "peak_vram_gb": peak_vram,
        "mean_iterates": spec.mean_iterates,
        "labeled_images": int(labeled_images),
        "v_dev_macro_f1_perseed_after_C": res.v_dev_macro_f1_after_C,
        "v_cal_macro_f1": res.v_cal_macro_f1_after_C,
        "logits_path": str(logits_dir),
        # extras beyond the A4 schema (the schema fields above are all present)
        "run_id": run_id,
        "schema": CKPT_VERSION,
        "smoke": bool(smoke),
        "batch_size": batch_size,
        "instance_type": instance_type or "local",
        "aws_run_id": aws_run_id or None,
        "s3_run": s3_run or None,
        "wall_clock_seconds": time.monotonic() - t_start,
        "eval_bundle": str(bundle_dir / f"{bundle['run_id']}_results.json"),
        "crop_aug": (
            {
                "enabled": True,
                "index_sha256": sha256_file(crop_index_path),
                "rules_version": crop_meta.get("rules_version"),
                "pad_frac": crop_meta.get("pad_frac"),
                "jitter": CROP_JITTER,
                "slab_a_uptake": crop_uptake,
            }
            if crop_aug
            else {"enabled": False}
        ),
    }
    _atomic_write_json(run_dir / "run_record.json", record)
    logger.success(f"run record written to {run_dir / 'run_record.json'} (A4 complete)")
    if wb:
        _wandb_log(
            wb,
            {
                "vdev/macro_f1_after_C": res.v_dev_macro_f1_after_C,
                "vcal/macro_f1_after_C": res.v_cal_macro_f1_after_C,
            },
        )
        _wandb_finish(wb)
    logger.success(f"{run_id} complete in {(time.monotonic() - t_start) / 60:.1f} min")


# ----------------------------------------------------------------------------- W&B (optional)
def _init_wandb(lane, spec, seed, prereg_id, track_tag, run_id):
    """W&B wiring per team runbook Section 7; never lets a logging failure kill a run."""
    if not os.environ.get("WANDB_API_KEY"):
        logger.info("WANDB_API_KEY not set; W&B disabled")
        return None
    try:
        import wandb

        return wandb.init(
            project=os.environ.get("WANDB_PROJECT", "idl-g30-loop"),
            entity=os.environ.get("WANDB_ENTITY") or None,
            name=run_id or f"{lane}/{spec.name}/s{seed}",
            group=f"{lane}/{spec.name}",
            tags=[track_tag, prereg_id or "no-prereg"],
            config={"lane": lane, "cell": spec.name, "seed": seed, "run_id": run_id},
            reinit=True,
        )
    except Exception as exc:
        logger.warning(f"W&B init failed ({exc}); continuing without it")
        return None


def _wandb_log(wb, payload: dict) -> None:
    try:
        wb.log(payload)
    except Exception as exc:
        logger.warning(f"W&B log failed ({exc})")


def _wandb_finish(wb) -> None:
    try:
        wb.finish()
    except Exception as exc:
        logger.warning(f"W&B finish failed ({exc})")


if __name__ == "__main__":
    app()
