"""Per-band camera-ID probe runner (build ticket NCS-GAP-4; gap_specs.md Section 7).

The 194-way camera-ID linear probe on pooled pre-logit features is the NCS program's master
falsifier (compendium Section 1: an intervention that helps OOD should *lower* camera-ID
recoverability). The estimator itself already exists — ``falsify_eval.camera_id_probe`` — and
is imported here unchanged so every probe number shares one code path (gap spec done-when 2).
What was missing (this module):

1. **Per-band probes** (the Phase-2 instrument; falsification runbook Part 2, "Per-band
   camera-ID probes"; compendium Section 10 Phase 2 note). The channel map under test
   (compendium Section 1 channel table): background/habitat is LOW spatial frequency, the
   sensor/IR fingerprint is HIGH spatial frequency. A pooled feature vector has no spatial
   bands to split, so — per the gap spec's chosen design (gap_specs.md Section 7.1/7.2) —
   band splitting happens **in the image domain**: ``low`` = Gaussian low-pass at a frozen
   cutoff kappa, ``high`` = the residual (image - low-pass), both fed through the SAME frozen
   trunk before the probe. A feature-space variant (split the embedding dims by a PCA basis
   or a fixed random orthogonal projection) is implemented as the documented **cheap proxy**
   only — it is marked ``feature_space_proxy: true`` in every output and is not the Phase-2
   instrument.
2. **A runner** (``run``): per-band probe accuracy with the same train/holdout protocol as
   ``camera_id_probe`` (slab-A probe-fit / sequence-disjoint probe-holdout), the chance
   baseline, and RankMe per band, on the trainer's ``features/`` npz dumps (or an
   eval_input-style npz for the feature-space path).
3. **A collector** (``collect``): aggregates per-run probe JSONs into the master-falsifier
   evidence table (run_id, lane, cell, seed, probe_full, probe_low, probe_high, chance,
   rankme) for the weekly readout, and applies the pre-registered Phase-2 kill checks:
   a camera-ID RISE in the expected band kills the arm (crop -> low band, bs -> high band;
   falsification runbook Trials 2a/2b); a drop in the *wrong* band is a channel-map
   correction, not a kill (compendium Section 10). The tool emits numbers, directions and
   flags only — verdicts belong to the aggregation ticket (NCS-GAP-3); a rise is reported
   next to the result, never suppressed (team runbook Section 8).

Filter constants (kappa, kernel) are frozen in the Phase-2 preregistration and never tuned on
results (gap spec Section 7.2); the defaults below are the proposed freeze values and every
probe JSON records exactly what was used.

CLI (run from the repo root):

    python -m iwild.eval.probes run --features $IWILD_MODELS_DIR/loop/L1/A/s0/features \
        --images-root $IWILD_DATA_DIR/raw/iwildcam_v2.0 --bands full,low,high \
        --extractor cell --ckpt $IWILD_MODELS_DIR/loop/L1/A/s0/epoch_ckpt/best.pt \
        --out reports/ascollab/probes
    python -m iwild.eval.probes run --features <features-dir> --space feature \
        --feature-split pca --bands low,high --out reports/ascollab/probes_proxy
    python -m iwild.eval.probes collect --runs-root reports/ascollab/probes \
        --out reports/ascollab/probes

Dependencies: numpy, scikit-learn (via iwild.eval.falsify_eval), typer, loguru. PIL and torch
are imported lazily and only for the image-domain extractor paths; the feature-space proxy
needs neither.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import typer
from loguru import logger
from tqdm import tqdm

from iwild.config import INTERIM_DATA_DIR, REPORTS_DIR
from iwild.eval.falsify_eval import camera_id_probe, rankme

app = typer.Typer()

PROBE_SCHEMA = "camera_probe/v1"
COLLECT_SCHEMA = "camera_probe/collect-v1"
BANDS = ("full", "low", "high")
DEFAULT_OUT_DIR = REPORTS_DIR / "ascollab" / "probes"
DEFAULT_SLABS = INTERIM_DATA_DIR / "loop" / "slabs.json"

# Frozen filter constants (gap_specs.md Section 7.2: "cutoff and kernel are constants frozen in
# the Phase-2 preregistration (never tuned on results)"). kappa is the Gaussian low-pass sigma
# in PIXELS (transfer H(f) = exp(-2 (pi kappa |f|)^2), |f| in cycles/pixel); the high band is
# the residual (image - low-pass). At 448 px the default cuts at ~21 cycles/image: scene layout
# passes, sensor grain does not. Overriding --kappa is a deviation and is recorded per file.
DEFAULT_KAPPA = 4.0
GAUSSIAN_KERNEL = "gaussian-fourier-reflect:sigma_px"

# Feature-space proxy (the documented cheap alternative, NOT the Phase-2 instrument): split
# pooled embedding dims by a PCA basis fit on the probe-fit split (or a fixed random orthogonal
# projection); the top half of the dims is "low", the residual "high". It localizes nothing
# spatial — it only tests whether linear probe signal concentrates in high-variance dims.
FEATURE_SPLIT_SEED = 30  # fixed for the program, like the probe split (cells.PROBE_SPLIT_SEED)
FEATURE_SPLIT_METHODS = ("pca", "random")

SYNTHETIC_EXTRACTOR_DIM = 256  # smoke/tests only; never attached to a card
PHASE2_TOKENS = ("crop", "bs")  # reserved later-stage cell suffixes (gap_specs.md Section 5.2)

ExtractFn = Callable[[list, list, str], np.ndarray]


# --------------------------------------------------------------------------- small helpers
def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2))
    os.replace(tmp, path)


def _json_safe(obj):
    """Make a payload strict-JSON safe: numpy scalars -> python, NaN/inf -> None."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_bands(bands: str) -> list:
    out = [b.strip() for b in bands.split(",") if b.strip()]
    bad = [b for b in out if b not in BANDS]
    if bad or not out:
        logger.error(f"--bands must be a comma list over {BANDS}; got {bands!r}")
        raise typer.Exit(code=1)
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- image-domain bands
def gaussian_lowpass(image: np.ndarray, kappa: float) -> np.ndarray:
    """Gaussian low-pass of one (H, W, C) float image at sigma = kappa pixels.

    Fourier-domain Gaussian (the transfer of a Gaussian PSF), with reflect padding of
    3*sigma so edges do not wrap. Deterministic; numpy only (gap spec: torchvision/numpy
    only, no new packages).
    """
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0, got {kappa}")
    h, w = image.shape[:2]
    pad = int(np.ceil(3.0 * kappa))
    pad = max(1, min(pad, h - 1, w - 1))  # reflect padding must be smaller than the image
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    hp, wp = padded.shape[:2]
    fy = np.fft.fftfreq(hp)[:, None]  # cycles/pixel
    fx = np.fft.fftfreq(wp)[None, :]
    r2 = fy**2 + fx**2
    transfer = np.exp(-2.0 * (np.pi * kappa) ** 2 * r2)
    spectrum = np.fft.fft2(padded, axes=(0, 1))
    low = np.fft.ifft2(spectrum * transfer[:, :, None], axes=(0, 1)).real
    hend, wend = pad + h, pad + w
    return low[pad:hend, pad:wend, :].astype(np.float32)


def apply_band(image: np.ndarray, band: str, kappa: float) -> np.ndarray:
    """`full` = unfiltered; `low` = Gaussian low-pass; `high` = residual (image - low-pass)."""
    if band == "full":
        return image.astype(np.float32)
    low = gaussian_lowpass(image, kappa)
    if band == "low":
        return low
    if band == "high":
        return (image - low).astype(np.float32)
    raise ValueError(f"unknown band {band!r} (have {BANDS})")


def _load_image(images_root: Path, filename: str) -> np.ndarray:
    """One image as (H, W, C) float32 in [0,1]; mirrors the trainer's <root>/train/ layout."""
    from PIL import Image  # lazy: only the image-domain path needs PIL

    path = images_root / "train" / filename
    if not path.is_file():
        path = images_root / filename
    if not path.is_file():
        raise FileNotFoundError(f"image not found under {images_root} (tried train/): {filename}")
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


# --------------------------------------------------------------------------- feature extractors
def synthetic_extractor(
    images: list, filenames: list, band: str, dim: int, seed: int
) -> np.ndarray:
    """Deterministic torch-free extractor for smoke tests ONLY (never attached to a card).

    16x16 block-average per channel, then a fixed seeded random projection to `dim` dims.
    Band filtering has a real effect through it (block means of the residual carry the
    high-frequency per-camera pattern; the habitat signature survives in the low band).
    """
    rng = np.random.default_rng(seed)
    side = 16
    coarse = []
    for img in images:
        h, w, c = img.shape
        bh, bw = max(1, h // side), max(1, w // side)
        crop = img[: side * bh, : side * bw, :]
        coarse.append(crop.reshape(side, bh, side, bw, c).mean(axis=(1, 3)).ravel())
    flat = np.stack(coarse).astype(np.float32)
    proj = rng.standard_normal((flat.shape[1], dim)).astype(np.float32) / np.sqrt(flat.shape[1])
    return (flat @ proj).astype(np.float32)


def make_cell_extractor(
    lane: str,
    cell: str,
    ckpt: Path,
    resolution: int,
    device: str = "cpu",
    batch_size: int = 32,
) -> ExtractFn:
    """Frozen-trunk extractor from a cell checkpoint (the real Phase-2 instrument).

    Rebuilds the lane/cell model with random init (weights come from the checkpoint), loads
    the adapter state dict, and mirrors the trainer's inference preprocess: the pinned
    image_base geometry (Resize((res,res)) -> ToTensor -> ImageNet-normalize) and the
    last-iterate pooled pre-logit feature (cells.last_iterate). For the `full` band the
    resize goes through PIL on uint8 — bit-identical to the trainer's SlabDataset path, which
    is what makes the full-band regression check meaningful; filtered bands carry signed
    residuals that uint8 cannot represent, so they resize in float (bilinear).
    """
    import torch  # lazy: iwild.eval stays torch-free unless this extractor is requested
    import torch.nn.functional as F
    from PIL import Image

    from iwild.modeling import cells

    spec = cells.parse_cell(cell)
    _model, adapter = cells.build_cell(lane, spec, pretrained=False)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    adapter.load_state_dict(state.get("model", state))
    adapter.to(torch.device(device)).eval()
    logger.info(
        f"cell extractor: lane {lane} cell {spec.name} from {ckpt} "
        f"@ {resolution}px on {device} (frozen, eval mode)"
    )

    def _extract(images: list, filenames: list, band: str) -> np.ndarray:
        feats = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                tensors = []
                j = min(i + batch_size, len(images))
                for img in images[i:j]:
                    if band == "full":
                        pil = Image.fromarray(np.round(img * 255.0).astype(np.uint8))
                        pil = pil.resize((resolution, resolution), Image.BILINEAR)
                        t = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)
                        t = t.permute(2, 0, 1)
                    else:
                        t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
                        t = F.interpolate(
                            t[None],
                            size=(resolution, resolution),
                            mode="bilinear",
                            align_corners=False,
                        )[0]
                    tensors.append(t)
                x = cells.normalize(torch.stack(tensors).to(device).float())
                _logits, feat = cells.last_iterate(adapter, x, spec.T)
                feats.append(feat.float().cpu().numpy())
        return np.concatenate(feats).astype(np.float32)

    return _extract


def _build_extractor(
    extractor: Optional[str],
    ckpt: Optional[Path],
    lane: str,
    cell: str,
    resolution: Optional[int],
    device: str,
    extractor_dim: int,
) -> ExtractFn:
    """Resolve the pluggable extractor callback (gap spec 7.2: feature extraction is a hook)."""
    name = extractor or ("cell" if ckpt else None)
    if name == "synthetic":
        logger.warning(
            "extractor=synthetic: smoke/tests only — synthetic features must never back a card"
        )
        return lambda imgs, fns, band: synthetic_extractor(imgs, fns, band, extractor_dim, 30)
    if name == "cell":
        if ckpt is None:
            logger.error("--extractor cell requires --ckpt (the run's frozen checkpoint)")
            raise typer.Exit(code=1)
        from iwild.modeling import cells  # lazy, torch-dependent

        res = resolution or cells.LANES[lane].resolution
        return make_cell_extractor(lane, cell, ckpt, res, device=device)
    logger.error(
        "image-domain bands need a feature extractor: pass --extractor cell --ckpt <ckpt> "
        "(real runs) or --extractor synthetic (smoke only)"
    )
    raise typer.Exit(code=1)


# --------------------------------------------------------------------------- features input
def _load_features_input(features: Path) -> dict:
    """Load the probe inputs from a run's features/ dir (trainer schema) or one eval npz.

    Trainer dir schema (gap_specs.md Section 3.4): probe_fit.npz / probe_holdout.npz /
    v_dev.npz, each with feat (fp16), y, camera, filename, sequence. The eval_input-style npz
    carries feat_probe_fit / cam_probe_fit / feat_probe_eval / cam_probe_eval / feat_vdev and
    no filenames/sequences, so it supports the stored-full probe and the feature-space proxy
    only (image-domain bands need filenames).
    """
    if features.is_dir():
        out = {"kind": "features-dir"}
        for name, key in (("fit", "probe_fit"), ("holdout", "probe_holdout"), ("vdev", "v_dev")):
            path = features / f"{key}.npz"
            if not path.is_file():
                if name == "vdev":
                    logger.warning(f"{path} missing; RankMe will be null")
                    out[name] = None
                    continue
                logger.error(f"required features file missing: {path}")
                raise typer.Exit(code=1)
            with np.load(path) as data:
                out[name] = {
                    "feat": data["feat"].astype(np.float32),
                    "feat_dtype": data["feat"].dtype,  # for the full-band regression check
                    "camera": data["camera"].astype(np.int64),
                    "filename": [str(f) for f in data["filename"]],
                    "sequence": data["sequence"] if "sequence" in data.files else None,
                }
        return out
    if features.is_file() and features.suffix == ".npz":
        with np.load(features) as data:
            need = ("feat_probe_fit", "cam_probe_fit", "feat_probe_eval", "cam_probe_eval")
            missing = [k for k in need if k not in data.files]
            if missing:
                logger.error(f"{features}: missing keys {missing} (eval_input schema)")
                raise typer.Exit(code=1)
            return {
                "kind": "eval-npz",
                "fit": {
                    "feat": data["feat_probe_fit"].astype(np.float32),
                    "camera": data["cam_probe_fit"].astype(np.int64),
                    "filename": None,
                    "sequence": None,
                },
                "holdout": {
                    "feat": data["feat_probe_eval"].astype(np.float32),
                    "camera": data["cam_probe_eval"].astype(np.int64),
                    "filename": None,
                    "sequence": None,
                },
                "vdev": (
                    {"feat": data["feat_vdev"].astype(np.float32)}
                    if "feat_vdev" in data.files
                    else None
                ),
            }
    logger.error(f"--features must be a features/ dir or an .npz file; got {features}")
    raise typer.Exit(code=1)


def _assert_probe_protocol(loaded: dict, slabs_path: Optional[Path]) -> None:
    """Gap spec Section 7.3: sequence-disjoint fit/holdout; probe cameras are slab-A only."""
    fit, holdout = loaded["fit"], loaded["holdout"]
    fit_cams, hold_cams = set(fit["camera"].tolist()), set(holdout["camera"].tolist())
    assert fit_cams == hold_cams, (
        "probe holdout must cover the same slab-A cameras as probe fit "
        f"(fit {len(fit_cams)}, holdout {len(hold_cams)})"
    )
    if fit["sequence"] is not None and holdout["sequence"] is not None:
        leak = set(fit["sequence"].tolist()) & set(holdout["sequence"].tolist())
        assert not leak, f"A2-style: {len(leak)} sequences cross the probe fit/holdout split"
        logger.info(f"probe protocol: sequence-disjoint fit/holdout over {len(fit_cams)} cameras")
    else:
        logger.warning("no sequence column in the features input; split disjointness unverified")
    slabs = slabs_path or (DEFAULT_SLABS if DEFAULT_SLABS.is_file() else None)
    if slabs is not None and Path(slabs).is_file():
        payload = json.loads(Path(slabs).read_text())
        slab_a = set(int(c) for c in payload["slabs"]["A"])
        outside = fit_cams - slab_a
        assert not outside, f"probe targets outside slab A: {sorted(outside)[:5]}..."
        logger.info(f"probe targets verified against slab A of {slabs} ({len(slab_a)} cameras)")
    else:
        logger.info("no slabs.json available; slab-A membership of probe cameras unverified")


# --------------------------------------------------------------------------- band features
def _extract_split(
    extract_fn: ExtractFn,
    images_root: Path,
    filenames: list,
    band: str,
    kappa: float,
    batch: int,
    desc: str,
) -> np.ndarray:
    """Filter every image to `band` and extract frozen-trunk features, in batches."""
    feats = []
    for i in tqdm(range(0, len(filenames), batch), desc=desc):
        j = min(i + batch, len(filenames))
        fns = filenames[i:j]
        imgs = [apply_band(_load_image(images_root, fn), band, kappa) for fn in fns]
        feats.append(extract_fn(imgs, fns, band))
    return np.concatenate(feats).astype(np.float32)


def _feature_space_split(loaded: dict, method: str, seed: int) -> dict:
    """Cheap proxy bands in embedding space (NOT the Phase-2 instrument; marked in output).

    The split basis is fit on the probe-fit split only (no holdout/v-dev leakage) and shared
    by every split. pca: top half of the principal axes = "low" (high-variance, global
    structure), residual = "high". random: fixed seeded orthogonal projection, first half of
    the rotated coordinates = "low".
    """
    fit = loaded["fit"]["feat"]
    dim = fit.shape[1]
    mean = fit.mean(axis=0, keepdims=True)
    if method == "pca":
        _u, _s, vt = np.linalg.svd(fit - mean, full_matrices=False)
        basis = vt  # rows ordered by decreasing variance; truncated at min(n, dim) rows
    elif method == "random":
        rng = np.random.default_rng(seed)
        q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
        basis = q * np.sign(np.diag(r))  # fixed sign convention -> deterministic basis
    else:
        logger.error(f"unknown --feature-split {method!r} (have {FEATURE_SPLIT_METHODS})")
        raise typer.Exit(code=1)
    basis = basis.astype(np.float32)
    n_components = basis.shape[0]
    k = max(1, n_components // 2)

    def _project(feat):
        centered = feat - mean
        return {
            "full": feat,
            "low": (centered @ basis[:k].T).astype(np.float32),
            "high": (centered @ basis[k:].T).astype(np.float32),
        }

    out = {"fit": _project(loaded["fit"]["feat"]), "holdout": _project(loaded["holdout"]["feat"])}
    out["vdev"] = _project(loaded["vdev"]["feat"]) if loaded["vdev"] is not None else None
    info = {"method": method, "seed": seed, "k_low_dims": k, "n_components": n_components}
    logger.warning(
        f"feature-space proxy ({method}, low = top {k}/{n_components} components): a cheap "
        "proxy for the image-domain bands — it localizes nothing spatial and is not the "
        "Phase-2 instrument"
    )
    return out, info


# --------------------------------------------------------------------------- run command
@app.command()
def run(
    features: Path = typer.Option(
        ...,
        "--features",
        help="run's features/ dir (probe_fit/probe_holdout/v_dev .npz) "
        "or one eval_input-style .npz",
    ),
    images_root: Optional[Path] = typer.Option(
        None, "--images-root", help="image root for the image-domain bands (train/ is tried first)"
    ),
    bands: str = typer.Option("full,low,high", "--bands", help="comma list over full,low,high"),
    space: str = typer.Option(
        "image", "--space", help="image (Phase-2 instrument) | feature (cheap proxy)"
    ),
    extractor: Optional[str] = typer.Option(
        None, "--extractor", help="cell (needs --ckpt) | synthetic (smoke only)"
    ),
    ckpt: Optional[Path] = typer.Option(None, "--ckpt", help="frozen checkpoint of the run"),
    lane: Optional[str] = typer.Option(None, "--lane", help="default: the run's run_record.json"),
    cell: Optional[str] = typer.Option(None, "--cell", help="default: the run's run_record.json"),
    seed: Optional[int] = typer.Option(None, "--seed", help="default: the run's run_record.json"),
    kappa: float = typer.Option(
        DEFAULT_KAPPA, "--kappa", help="Gaussian low-pass sigma in px (frozen in the prereg)"
    ),
    feature_split: str = typer.Option("pca", "--feature-split", help="pca | random (proxy only)"),
    extractor_dim: int = typer.Option(SYNTHETIC_EXTRACTOR_DIM, "--extractor-dim"),
    resolution: Optional[int] = typer.Option(
        None, "--resolution", help="cell extractor input resolution (default: lane table)"
    ),
    device: str = typer.Option("cpu", "--device", help="cell extractor device"),
    image_batch: int = typer.Option(32, "--image-batch"),
    full_tol: float = typer.Option(
        0.0, "--full-tol", help="max |diff| allowed by the full-band regression check"
    ),
    slabs_path: Optional[Path] = typer.Option(
        None, "--slabs-path", help="slabs.json for the slab-A membership assertion"
    ),
    out: Path = typer.Option(DEFAULT_OUT_DIR, "--out", help="output dir for probe JSONs"),
):
    """Run the 194-way camera-ID probe (+ chance, RankMe) per band for one run.

    Writes <out>/<run_id>_probe_<band>.json (schema camera_probe/v1) per requested band. The
    full band uses the run's stored features (identical numbers to the run's eval bundle);
    low/high are image-domain filtered re-extractions (--images-root + extractor) or the
    clearly-marked feature-space proxy (--space feature).
    """
    band_list = _parse_bands(bands)
    if space not in ("image", "feature"):
        logger.error(f"--space must be image|feature, got {space!r}")
        raise typer.Exit(code=1)
    loaded = _load_features_input(features)
    _assert_probe_protocol(loaded, slabs_path)
    if kappa != DEFAULT_KAPPA:
        logger.warning(
            f"--kappa {kappa} != the frozen default {DEFAULT_KAPPA}: filter constants are "
            "prereg-frozen; this deviation is recorded in every probe JSON"
        )

    # identity + A4 chain: CLI overrides, else the run's run_record.json (features dir parent)
    record = {}
    if features.is_dir() and (features.parent / "run_record.json").is_file():
        record = json.loads((features.parent / "run_record.json").read_text())
    lane = lane or record.get("lane")
    cell = cell or record.get("cell")
    seed = seed if seed is not None else record.get("seed")
    if lane is None or cell is None or seed is None:
        logger.error(
            "lane/cell/seed unknown: pass --lane/--cell/--seed or point --features at "
            "a run dir with run_record.json"
        )
        raise typer.Exit(code=1)
    run_id = record.get("run_id") or f"{lane}-{cell}-s{seed}".replace("+", "")
    ckpt_sha = _sha256_file(ckpt) if ckpt and ckpt.is_file() else None
    if ckpt and ckpt_sha is None:
        logger.warning(f"--ckpt {ckpt} not found; ckpt_sha256 recorded as null")

    # which bands need the extractor: image-space low/high, plus the full-band regression
    # check whenever images are available (gap spec 7.3 band discipline)
    need_extract = (
        space == "image"
        and images_root is not None
        and (any(b != "full" for b in band_list) or "full" in band_list)
    )
    extract_fn = None
    if need_extract:
        extract_fn = _build_extractor(
            extractor, ckpt, lane, cell, resolution, device, extractor_dim
        )
    elif space == "image" and any(b != "full" for b in band_list):
        logger.error(
            "image-domain low/high bands need --images-root (plus an extractor); "
            "or use --space feature for the cheap proxy"
        )
        raise typer.Exit(code=1)

    # per-band features: {band: {"fit": ..., "holdout": ..., "vdev": ...}}
    band_feats: dict = {}
    full_check = None
    proxy_info = None
    if "full" in band_list or any(b != "full" for b in band_list):
        band_feats["full"] = {
            "fit": loaded["fit"]["feat"],
            "holdout": loaded["holdout"]["feat"],
            "vdev": loaded["vdev"]["feat"] if loaded["vdev"] is not None else None,
        }
    if extract_fn is not None:
        extracted = {}
        for name in ("fit", "holdout", "vdev"):
            split = loaded[name]
            if split is None:
                extracted[name] = None
                continue
            if split.get("filename") is None:
                logger.error(
                    "eval-npz inputs carry no filenames; image-domain extraction "
                    "needs the run's features/ dir"
                )
                raise typer.Exit(code=1)
            extracted[name] = {}
            for band in band_list:
                extracted[name][band] = _extract_split(
                    extract_fn,
                    images_root,
                    split["filename"],
                    band,
                    kappa,
                    image_batch,
                    f"{band} {name}",
                )
        # full-band regression check (gap spec 7.3): extracted full must reproduce the
        # trainer's stored features on the same preprocess, or the run is flagged. The
        # comparison happens in the STORED dtype (fp16 on disk): float32 extraction -> fp16
        # must be bit-identical when the preprocess matches.
        full_check = {"tolerance": full_tol, "splits": {}, "match": True}
        for name in ("fit", "holdout", "vdev"):
            if extracted[name] is None or "full" not in extracted[name]:
                continue
            stored = loaded[name]["feat"]
            dtype = loaded[name].get("feat_dtype", stored.dtype)
            got = extracted[name]["full"].astype(dtype)
            max_diff = float(
                np.abs(got.astype(np.float64) - stored.astype(dtype).astype(np.float64)).max()
            )
            ok = max_diff <= full_tol
            full_check["splits"][name] = {"max_abs_diff": max_diff, "match": ok}
            full_check["match"] = full_check["match"] and ok
            if not ok:
                logger.error(
                    f"full-band regression check FAILED on {name}: max|diff|={max_diff:.3e} > "
                    f"{full_tol} — the run is flagged, not averaged in (gap spec 7.3)"
                )
        if full_check["match"]:
            logger.info(
                "full-band regression check: extracted features reproduce the stored "
                "trainer features exactly"
            )
    if space == "feature" and any(b != "full" for b in band_list):
        proxy, proxy_info = _feature_space_split(loaded, feature_split, FEATURE_SPLIT_SEED)
        for band in band_list:
            if band == "full":
                continue
            band_feats[band] = {name: proxy[name][band] for name in ("fit", "holdout", "vdev")}
    elif extract_fn is not None:
        for band in band_list:
            if band == "full":
                continue
            band_feats[band] = {
                name: (extracted[name][band] if extracted[name] is not None else None)
                for name in ("fit", "holdout", "vdev")
            }

    # probe + RankMe per band, one JSON per band (schema camera_probe/v1)
    out.mkdir(parents=True, exist_ok=True)
    for band in band_list:
        feats = band_feats.get(band)
        if feats is None or feats["fit"] is None or feats["holdout"] is None:
            logger.error(f"band {band}: features unavailable; skipping")
            continue
        probe = camera_id_probe(
            feats["fit"], loaded["fit"]["camera"], feats["holdout"], loaded["holdout"]["camera"]
        )
        rk = rankme(feats["vdev"]) if feats["vdev"] is not None else None
        payload = {
            "lane": lane,
            "cell": cell,
            "seed": int(seed),
            "band": band,
            "probe_acc": probe["probe_acc"],
            "probe_chance": probe["chance"],
            "n_cameras": probe["n_cameras"],
            "n_eval_seen": probe["n_eval_seen"],
            "rankme": rk,
            "n_fit": int(feats["fit"].shape[0]),
            "n_eval": int(feats["holdout"].shape[0]),
            "feature_layer": "pooled_pre_logit",
            "feature_space_proxy": space == "feature" and band != "full",
            "ckpt_sha256": ckpt_sha,
            "filter": (
                {"band": band, "space": "feature", **(proxy_info or {})}
                if space == "feature" and band != "full"
                else {"band": band, "space": space, "kappa": kappa, "kernel": GAUSSIAN_KERNEL}
            ),
            "extractor": extractor or ("cell" if ckpt else None),
            "full_band_check": full_check if band == "full" else None,
            "manifest_sha256": record.get("manifest_sha256"),
            "prereg_id": record.get("prereg_id"),
            "git_sha": record.get("git_sha"),
            "run_id": run_id,
            "generated_on": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "schema": PROBE_SCHEMA,
        }
        path = out / f"{run_id}_probe_{band}.json"
        _atomic_write_json(path, payload)
        rk_str = "null" if rk is None else f"{rk:.1f}"
        logger.success(
            f"{run_id} [{band}]: probe={probe['probe_acc']:.4f} (chance {probe['chance']:.4f}, "
            f"{probe['n_cameras']} cameras) rankme={rk_str} -> {path}"
        )


# --------------------------------------------------------------------------- collect command
def _phase2_base_cell(cell: str) -> tuple:
    """Strip a Phase-2 suffix (+crop / +bs) -> (base cell, token); (None, None) otherwise."""
    for token in PHASE2_TOKENS:
        suffix = "+" + token
        if cell.endswith(suffix):
            return cell[: -len(suffix)], token
    return None, None


def _load_probe_jsons(runs_root: Path) -> dict:
    """Group every camera_probe/v1 JSON under runs_root by run_id -> {band: payload}."""
    paths = sorted(runs_root.rglob("*_probe_*.json"))
    if not paths:
        logger.error(f"no *_probe_*.json under {runs_root}")
        raise typer.Exit(code=1)
    runs: dict = {}
    for path in paths:
        payload = json.loads(path.read_text())
        if payload.get("schema") != PROBE_SCHEMA:
            logger.warning(
                f"{path}: schema {payload.get('schema')!r} != {PROBE_SCHEMA!r}; skipped"
            )
            continue
        run_id, band = payload["run_id"], payload["band"]
        if band in runs.setdefault(run_id, {}):
            logger.error(f"duplicate probe JSON for {run_id} band {band} ({path})")
            raise typer.Exit(code=1)
        runs[run_id][band] = payload
    logger.info(
        f"collected {sum(len(b) for b in runs.values())} probe JSONs "
        f"over {len(runs)} runs from {runs_root}"
    )
    return runs


def _delta(arm: Optional[float], base: Optional[float]) -> Optional[float]:
    if arm is None or base is None:
        return None
    return float(arm - base)


def _build_table(runs: dict, rise_tol: float) -> tuple:
    """One row per run + the pre-registered flag list (Phase-2 kill checks, rise-vs-A)."""
    index = {}
    for run_id, bands in runs.items():
        any_band = next(iter(bands.values()))
        index[(any_band["lane"], int(any_band["seed"]), any_band["cell"])] = run_id

    def _acc(run_id, band):
        payload = runs[run_id].get(band)
        return payload["probe_acc"] if payload else None

    rows, flags = [], []
    for run_id, bands in sorted(runs.items()):
        any_band = next(iter(bands.values()))
        lane, cell, seed = any_band["lane"], any_band["cell"], int(any_band["seed"])
        full = bands.get("full")
        full_check = full.get("full_band_check") if full is not None else None
        flagged = full_check is not None and not full_check.get("match", True)
        row = {
            "run_id": run_id,
            "lane": lane,
            "cell": cell,
            "seed": seed,
            "probe_full": _acc(run_id, "full"),
            "probe_low": _acc(run_id, "low"),
            "probe_high": _acc(run_id, "high"),
            "chance": (full or any_band)["probe_chance"],
            "rankme": (full or {}).get("rankme"),
            "rankme_low": (bands.get("low") or {}).get("rankme"),
            "rankme_high": (bands.get("high") or {}).get("rankme"),
            "n_cameras": (full or any_band)["n_cameras"],
            "feature_space_proxy": any(b.get("feature_space_proxy") for b in bands.values()),
            "full_band_check_ok": (
                None
                if full is None or full.get("full_band_check") is None
                else bool(full["full_band_check"].get("match"))
            ),
            "manifest_sha256": (full or any_band).get("manifest_sha256"),
            "base_run_id": None,
            "delta_full_vs_A": None,
            "delta_low_vs_base": None,
            "delta_high_vs_base": None,
            "kill_flag": False,
            "flags": [],
            "notes": [],
        }
        if flagged:
            row["notes"].append(
                "full-band regression check failed — flagged, not averaged in (gap spec 7.3)"
            )
            rows.append(row)
            continue

        # descriptive master-falsifier reading vs cell A (compendium 8.5): a rise is reported
        a_id = index.get((lane, seed, "A"))
        if a_id is not None and cell != "A" and not row["feature_space_proxy"]:
            row["delta_full_vs_A"] = _delta(row["probe_full"], _acc(a_id, "full"))
            if row["delta_full_vs_A"] is not None and row["delta_full_vs_A"] > rise_tol:
                flags.append(
                    {
                        "run_id": run_id,
                        "lane": lane,
                        "cell": cell,
                        "seed": seed,
                        "kind": "RISE-vs-A",
                        "rule": "probe rise vs cell A (compendium 8.5)",
                        "band": "full",
                        "probe_arm": row["probe_full"],
                        "probe_base": _acc(a_id, "full"),
                        "base_run_id": a_id,
                        "delta": row["delta_full_vs_A"],
                        "tol": rise_tol,
                        "note": "descriptive red flag; verdicts belong to the aggregation ticket",
                    }
                )
                row["flags"].append("RISE-vs-A")

        # Phase-2 kill checks (falsification runbook Trials 2a/2b): the expected band must FALL
        base_cell, token = _phase2_base_cell(cell)
        if token is not None:
            base_id = index.get((lane, seed, base_cell))
            row["base_run_id"] = base_id
            if base_id is None:
                row["notes"].append(
                    f"no base run {base_cell!r} at seed {seed}; kill check skipped"
                )
            elif row["feature_space_proxy"]:
                row["notes"].append(
                    "feature-space proxy row; Phase-2 kill checks need " "image-domain bands"
                )
            else:
                expected = "low" if token == "crop" else "high"
                other = "high" if token == "crop" else "low"
                d_exp = _delta(row[f"probe_{expected}"], _acc(base_id, expected))
                d_oth = _delta(row[f"probe_{other}"], _acc(base_id, other))
                row[f"delta_{expected}_vs_base"] = d_exp
                row[f"delta_{other}_vs_base"] = d_oth
                if d_exp is None:
                    row["notes"].append(f"band {expected} missing; kill check skipped")
                elif d_exp > rise_tol:
                    flags.append(
                        {
                            "run_id": run_id,
                            "lane": lane,
                            "cell": cell,
                            "seed": seed,
                            "kind": "KILL",
                            "rule": f"+{token}: {expected}-band camera-ID probe must fall "
                            f"(runbook Trial 2{'a' if token == 'crop' else 'b'})",
                            "band": expected,
                            "probe_arm": row[f"probe_{expected}"],
                            "probe_base": _acc(base_id, expected),
                            "base_run_id": base_id,
                            "delta": d_exp,
                            "tol": rise_tol,
                            "note": "a rise means the arm leaked a new camera-correlated artifact",
                        }
                    )
                    row["kill_flag"] = True
                    row["flags"].append("KILL")
                elif d_oth is not None and d_oth < -rise_tol and d_exp >= -rise_tol:
                    flags.append(
                        {
                            "run_id": run_id,
                            "lane": lane,
                            "cell": cell,
                            "seed": seed,
                            "kind": "MAP-MISMATCH",
                            "rule": "the drop showed up in the wrong band — a channel-map "
                            "correction, not a failure (compendium Section 10 Phase 2)",
                            "band": other,
                            "probe_arm": row[f"probe_{other}"],
                            "probe_base": _acc(base_id, other),
                            "base_run_id": base_id,
                            "delta": d_oth,
                            "tol": rise_tol,
                            "note": "the channel map, not the arm, is corrected",
                        }
                    )
                    row["flags"].append("MAP-MISMATCH")
                if d_oth is not None and d_oth > rise_tol:
                    row["flags"].append(f"RISE-{other}")
                    row["notes"].append(
                        f"{other}-band probe also rose ({d_oth:+.4f}); reported, not suppressed"
                    )
        rows.append(row)
    return rows, flags


@app.command()
def collect(
    runs_root: Path = typer.Option(
        DEFAULT_OUT_DIR, "--runs-root", help="dir tree with *_probe_*.json files"
    ),
    out: Path = typer.Option(DEFAULT_OUT_DIR, "--out", help="output dir for the table"),
    rise_tol: float = typer.Option(
        0.0, "--rise-tol", help="probe rise above this counts as a rise (pre-registered: 0)"
    ),
):
    """Aggregate per-run probe JSONs into the master-falsifier evidence table.

    Writes <out>/probe_table.json (schema camera_probe/collect-v1) and probe_table.csv with
    one row per run (run_id, lane, cell, seed, probe_full, probe_low, probe_high, chance,
    rankme, deltas vs cell A / the Phase-2 base, kill flags) — the table the weekly readout
    pastes and the aggregation ticket (NCS-GAP-3) reads for its master_falsifier block.
    """
    runs = _load_probe_jsons(runs_root)
    rows, flags = _build_table(runs, rise_tol)
    table = {
        "schema": COLLECT_SCHEMA,
        "generated_on": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runs_root": str(runs_root),
        "rise_tol": rise_tol,
        "n_runs": len(rows),
        "rows": rows,
        "flags": flags,
    }
    out.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out / "probe_table.json", table)
    columns = [
        "run_id",
        "lane",
        "cell",
        "seed",
        "probe_full",
        "probe_low",
        "probe_high",
        "chance",
        "rankme",
        "rankme_low",
        "rankme_high",
        "n_cameras",
        "delta_full_vs_A",
        "delta_low_vs_base",
        "delta_high_vs_base",
        "kill_flag",
        "flags",
        "notes",
        "feature_space_proxy",
        "full_band_check_ok",
        "base_run_id",
        "manifest_sha256",
    ]
    lines = [",".join(columns)]
    for row in rows:
        lines.append(",".join(_csv_cell(row.get(c)) for c in columns))
    tmp = (out / "probe_table.csv").with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, out / "probe_table.csv")
    for row in rows:
        logger.info(
            f"{row['run_id']:>16} [{row['cell']:>10}] full={_fmt(row['probe_full'])} "
            f"low={_fmt(row['probe_low'])} high={_fmt(row['probe_high'])} "
            f"chance={_fmt(row['chance'])} rankme={_fmt(row['rankme'], 1)} "
            f"kill={row['kill_flag']} flags={row['flags'] or '-'}"
        )
    n_kill = sum(1 for f in flags if f["kind"] == "KILL")
    logger.success(
        f"probe table: {len(rows)} runs, {len(flags)} flags ({n_kill} KILL) -> "
        f"{out / 'probe_table.json'} (+ probe_table.csv)"
    )


def _fmt(value, digits: int = 4) -> str:
    return "nan" if value is None else f"{value:.{digits}f}"


def _csv_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        value = ";".join(str(v) for v in value)
    elif isinstance(value, float):
        value = "" if not np.isfinite(value) else f"{value:.6f}"
    else:
        value = str(value)
    if any(ch in value for ch in ',"'):
        value = '"' + value.replace('"', '""') + '"'
    return value


if __name__ == "__main__":
    app()
