"""Shared module for the ILLUM1 Molab notebooks: CLAHE + FDA augmentation + illumination-equivariance loss.

Canonical source for the standalone notebooks in this directory; embedded (base64) into
00/01/02 by make_standalone.py. Never hand-edit the embedded copies.

Scope note: this module validates the ILLUM1 components and pipeline end-to-end (smoke scale).
The card runs of prereg_ILLUM1_AB1 use the repo AutoFT trainer (iwild.modeling) with the full
9-term LearnedLoss; here the baseline arm is CE (+ optional FLYP) + the illum term, which is
sufficient to exercise every ILLUM1-specific mechanism.
"""

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

VERSION = "0.1.0"

# ── Frozen card parameters (prereg_ILLUM1_AB1.template.json) ─────────────────
FROZEN = {
    "clahe": {"space": "LAB", "channel": "L", "clip_limit": 2.0, "tile_grid": (8, 8)},
    "fda": {"beta": 0.01, "apply_prob": 0.5},
    "illum_loss": {
        "weight_init": 1.0,
        "search_log_uniform": (1e-3, 1e1),
        "teacher_transforms": ("msr", "gray_world", "homomorphic"),
    },
    "arms": ("A", "B", "C", "D", "E"),
    "seeds": (0, 1, 2),
}

ARM_COMPONENTS = {
    "A": {"clahe": False, "fda": False, "illum": False},
    "B": {"clahe": True, "fda": False, "illum": False},
    "C": {"clahe": False, "fda": True, "illum": False},
    "D": {"clahe": False, "fda": False, "illum": True},
    "E": {"clahe": True, "fda": True, "illum": True},
}

WORK_ROOT = Path(os.environ.get("ILLUM1_WORK_ROOT", str(Path.home() / "illum1"))).expanduser()
RUNS_DIR = WORK_ROOT / "runs"
CACHE_DIR = WORK_ROOT / "cache"


# ── Seeding / io ─────────────────────────────────────────────────────────────
def set_seed(seed: int):
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


# ── Illumination statistics (night slice, probe band) ────────────────────────
def luminance(rgb: np.ndarray) -> float:
    """Per-image mean HSV V in [0, 1] (the M1/night-slice statistic)."""
    from matplotlib.colors import rgb_to_hsv

    x = rgb.astype(np.float32) / 255.0 if rgb.dtype != np.float32 else rgb
    return float(rgb_to_hsv(np.clip(x, 0, 1)).reshape(-1, 3)[:, 2].mean())


def illum_stats(rgb: np.ndarray) -> np.ndarray:
    """Illumination band statistics appended to features for the probe band:
    mean RGB, std RGB, luminance, global contrast (std of gray)."""
    x = rgb.astype(np.float32) / 255.0
    gray = x.mean(axis=2)
    return np.concatenate([x.reshape(-1, 3).mean(0), x.reshape(-1, 3).std(0),
                           [luminance(rgb)], [gray.std()]])


# ── CLAHE (frozen: LAB luminance, clip 2.0, 8x8) ─────────────────────────────
def clahe_lab(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid=(8, 8)) -> np.ndarray:
    """CLAHE on the LAB-L channel only; rgb is HxWx3 uint8 RGB."""
    import cv2

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_channel = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2RGB)


# ── Teacher transforms for the illumination-equivariance loss ────────────────
def gray_world(x: np.ndarray) -> np.ndarray:
    """Channel gains so each channel mean equals the overall mean."""
    xf = x.astype(np.float32) + 1e-6
    gains = xf.reshape(-1, 3).mean(0, keepdims=True)
    gains = gains / gains.mean()
    return np.clip(xf / gains.reshape(1, 1, 3), 0, 255).astype(x.dtype)


def msr(x: np.ndarray, sigmas=(15, 80, 250)) -> np.ndarray:
    """Multi-scale Retinex (log-domain division by Gaussian-blurred luminance)."""
    import cv2

    out = np.zeros_like(x, dtype=np.float32)
    for c in range(3):
        xc = x[..., c].astype(np.float32) + 1.0
        acc = np.zeros_like(xc)
        for s in sigmas:
            blur = cv2.GaussianBlur(xc, (0, 0), s)
            acc += np.log(xc) - np.log(blur + 1.0)
        out[..., c] = acc / len(sigmas)
    out = (out - out.min()) / (out.max() - out.min() + 1e-6)
    return (out * 255).astype(x.dtype)


def homomorphic(x: np.ndarray, cutoff: float = 30.0) -> np.ndarray:
    """Log-domain FFT high-pass: removes the smooth additive illumination term."""
    from scipy.fft import fft2, fftshift, ifft2, ifftshift

    out = np.zeros_like(x, dtype=np.float32)
    rows, cols = x.shape[:2]
    mask = np.ones((rows, cols), np.float32)
    center = (rows // 2, cols // 2)
    yy, xx = np.mgrid[0:rows, 0:cols]
    mask[(yy - center[0]) ** 2 + (xx - center[1]) ** 2 < cutoff**2] = 0.0
    for c in range(3):
        log_i = np.log(x[..., c].astype(np.float32) + 1.0)
        hp = np.real(ifft2(ifftshift(fftshift(fft2(log_i)) * mask)))
        hp = hp - hp.min()
        out[..., c] = hp / (hp.max() + 1e-6) * 255
    return out.astype(x.dtype)


TEACHER_TRANSFORMS = {"msr": msr, "gray_world": gray_world, "homomorphic": homomorphic}


# ── FDA: low-frequency amplitude swap between two images ────────────────────
def fda_swap_np(src: np.ndarray, partner: np.ndarray, beta: float = 0.01) -> np.ndarray:
    """Replace the lowest-frequency beta-fraction amplitude content of src with partner's.

    Operates per channel on centered-FFT amplitude. Deterministic given the pair.
    """
    from scipy.fft import fft2, fftshift, ifft2, ifftshift

    out = np.empty_like(src)
    for c in range(3):
        fs = fftshift(fft2(src[..., c].astype(np.float32)))
        fp = fftshift(fft2(partner[..., c].astype(np.float32)))
        h, w = src.shape[:2]
        rh, rw = max(1, int(h * beta)), max(1, int(w * beta))
        cy, cx = h // 2, w // 2
        sl = (slice(cy - rh, cy + rh + 1), slice(cx - rw, cx + rw + 1))
        fs[sl] = fp[sl]
        out[..., c] = np.clip(np.abs(ifft2(ifftshift(fs))), 0, 255)
    return out.astype(src.dtype)


def make_fda_partner_index(locations: np.ndarray, same_split_mask: np.ndarray = None):
    """partner(i) = uniform random index with a DIFFERENT location (same split)."""
    rng = np.random.default_rng(0)
    partners = np.arange(len(locations))
    for _ in range(8):  # few rejection passes suffice; fall back to roll on failure
        cand = rng.permutation(len(locations))
        ok = (locations[cand] != locations) if same_split_mask is None else (
            (locations[cand] != locations) & same_split_mask[cand]
        )
        partners[ok] = cand[ok]
    leftover = partners == np.arange(len(locations))
    if leftover.any():
        partners[leftover] = (np.nonzero(leftover)[0] + 1) % len(locations)
    return partners


# ── Illumination-equivariance loss ───────────────────────────────────────────
def sym_kl(student_logits, teacher_logits):
    import torch

    s = torch.log_softmax(student_logits, dim=1)
    t = torch.log_softmax(teacher_logits, dim=1)
    ps, pt = s.exp(), t.exp()
    return ((ps * (s - t)).sum(1).mean() + (pt * (t - s)).sum(1).mean()) / 2


# ── Metrics: macro F1, AURC, selective risk, probes ─────────────────────────
def macro_f1(logits: np.ndarray, labels: np.ndarray, empty_label: int = 0):
    from sklearn.metrics import f1_score

    pred = logits.argmax(1)
    mf1 = float(f1_score(labels, pred, average="macro"))
    ef1 = float(f1_score(labels == empty_label, pred == empty_label))
    return mf1, ef1


def selective_curve(logits: np.ndarray, labels: np.ndarray):
    """Returns (coverages, risks, msp): risk = 1 - accuracy among the top-confidence points."""
    msp = logits.max(1)
    correct = (logits.argmax(1) == labels).astype(np.float64)
    order = np.argsort(-msp)
    cov = np.cumsum(np.ones_like(correct)) / len(correct)
    risk = 1.0 - np.cumsum(correct[order]) / np.cumsum(np.ones_like(correct))
    return cov, risk, msp


def aurc(logits: np.ndarray, labels: np.ndarray) -> float:
    cov, risk, _ = selective_curve(logits, labels)
    trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy>=2.0 renamed trapz
    return float(trapz(risk, cov))


def selective_risk(logits: np.ndarray, labels: np.ndarray, coverage: float) -> float:
    cov, risk, _ = selective_curve(logits, labels)
    idx = np.searchsorted(cov, coverage)
    idx = min(idx, len(risk) - 1)
    return float(risk[idx])


def linear_probe(features: np.ndarray, targets: np.ndarray, seed: int = 0, max_train: int = 20000):
    """Half/half split logistic regression; returns test accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    n = len(features)
    if n > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, max_train, replace=False)
        features, targets = features[idx], targets[idx]
    xtr, xte, ytr, yte = train_test_split(
        features, targets, test_size=0.5, random_state=seed, stratify=targets
    )
    clf = LogisticRegression(max_iter=2000, C=0.1)
    clf.fit(xtr, ytr)
    return float(clf.score(xte, yte))


def camera_probe(features, images, locations, band: str = "full", seed: int = 0):
    """194-way-style camera-ID probe. band='full': features only; band='illum_stats':
    features + the illumination-statistics block (the Molab operationalization of the
    low-pass/illumination band in prereg_ILLUM1_AB1)."""
    if band == "illum_stats":
        stats = np.stack([illum_stats(im) for im in images])
        features = np.concatenate([features, stats], axis=1)
    return linear_probe(np.asarray(features), np.asarray(locations), seed=seed)


# ── Run record (contract: JSON + per-sample npz) ─────────────────────────────
def save_run(run_dir: Path, record: dict, logits=None, labels=None, locations=None,
             luminances=None, features=None, images=None, is_night=None, split="ood_val"):
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / f"run_record_{split}.json", record)
    if logits is not None:
        np.savez_compressed(
            run_dir / f"logits_{split}.npz",
            logits=logits, labels=labels, locations=locations,
            luminance=luminances, features=features, images=images, is_night=is_night,
        )


def camera_bootstrap_delta(values_a, values_b, locations, b=1000, seed=0):
    """Camera-cluster bootstrap of delta = mean(B) - mean(A) with shared resamples.

    values_* are per-sample metric inputs (e.g. correct flags); the metric is the mean.
    Returns (delta, one_sided_95_lower_bound).
    """
    rng = np.random.default_rng(seed)
    cams = np.unique(locations)
    cam_index = {c: i for i, c in enumerate(cams)}
    loc_idx = np.array([cam_index[c] for c in locations])
    a = np.asarray(values_a, dtype=np.float64)
    bb = np.asarray(values_b, dtype=np.float64)
    deltas = np.empty(b)
    for i in range(b):
        samp = rng.choice(len(cams), len(cams), replace=True)
        mask = np.isin(loc_idx, samp)
        deltas[i] = bb[mask].mean() - a[mask].mean()
    return float(bb.mean() - a.mean()), float(np.percentile(deltas, 5))


def tracking_row(record: dict) -> dict:
    """The fields the tracking sheet wants (team runbook tracking-row schema, AutoFT lane)."""
    return {
        "run_id": record["run_id"],
        "arm": record["arm"],
        "seed": record["seed"],
        "track_tag": record["track_tag"],
        "prereg_id": record["prereg_id"],
        "v_dev_macro_f1": record.get("ood_val_macro_f1"),
        "empty_class_f1": record.get("empty_class_f1"),
        "aurc": record.get("aurc"),
        "sel_risk_80": record.get("sel_risk_80"),
        "sel_risk_90": record.get("sel_risk_90"),
        "gpu_hours": record.get("gpu_hours", record.get("wall_hours")),
        "logits_path": record.get("logits_path"),
        "deviation": "",
    }


# ── Toy camera-trap fallback (no credentials / no dataset on Molab) ──────────
class ToyCameraTraps:
    """Synthetic camera-trap-like images with per-camera illumination nuisance.

    Each camera has a frozen color temperature, exposure bias, and IR-night mode; images
    carry datetime (day/night), location id, and a label in {0=empty, 1..k species}.
    The nuisance is strong enough that a model CAN key on illumination statistics,
    which is all the ILLUM1 machinery needs to be exercised.
    """

    N_SPECIES = 5
    EMPTY = 0

    def __init__(self, n_cameras: int = 12, images_per_camera: int = 120, img_size: int = 96,
                 seed: int = 0):
        self.n_cameras = n_cameras
        self.images_per_camera = images_per_camera
        self.img_size = img_size
        self.seed = seed
        self._build()

    def _build(self):
        rng = np.random.default_rng(self.seed)
        n, s = self.n_cameras * self.images_per_camera, self.img_size
        self.images = np.zeros((n, s, s, 3), np.uint8)
        # ~35% empty, mirroring iWildCam (keeps the empty-class guard meaningful)
        self.labels = (rng.random(n) < 0.35).astype(int)
        animal = self.labels == 0
        self.labels[animal] = rng.integers(1, self.N_SPECIES + 1, animal.sum())
        self.locations = np.repeat(np.arange(self.n_cameras), self.images_per_camera)
        hours = rng.integers(0, 24, n)
        self.hours = hours
        self.is_night = (hours < 6) | (hours >= 19)
        # per-camera frozen nuisance
        color_temps = rng.uniform(0.7, 1.3, (self.n_cameras, 3))
        exposures = rng.uniform(0.55, 1.25, self.n_cameras)
        # per-species frozen signature: radius and shade range (this is what makes the toy
        # learnable; the per-camera gain/exposure/IR nuisance stays independent of it)
        sp_radius = rng.uniform(0.08, 0.28, self.N_SPECIES + 1) * s  # index 0 unused (empty)
        sp_shade = rng.uniform(0.25, 0.75, self.N_SPECIES + 1)
        sp_night_bias = rng.uniform(0.0, 1.0, self.N_SPECIES + 1)  # some species are night-active
        for cam in range(self.n_cameras):
            idx = np.nonzero(self.locations == cam)[0]
            gain = color_temps[cam] * exposures[cam]
            for j in idx:
                night = self.is_night[j]
                yy = np.linspace(0, 1, s)[:, None]
                xx = np.linspace(0, 1, s)[None, :]
                base = 40 + 140 * (0.35 * yy + 0.65 * np.exp(-((xx - 0.5) ** 2) / 0.25))
                img = np.ones((s, s, 3)) * base[..., None] * gain
                if night:  # IR mode: grayscale, noisier, low contrast
                    img = img.mean(axis=2, keepdims=True) * np.ones((1, 1, 3))
                    img += rng.normal(0, 14, img.shape)
                lab = self.labels[j]
                if lab != self.EMPTY:
                    # species-conditional appearance; night-biased species get a contrast boost
                    # in IR so the illumination channel is genuinely confounded with class
                    boost = 1.0 + (0.3 * sp_night_bias[lab] if night else 0.0)
                    cy, cx = rng.integers(s // 4, 3 * s // 4, 2)
                    r = max(4, int(sp_radius[lab] * rng.uniform(0.85, 1.15)))
                    yy2, xx2 = np.mgrid[0:s, 0:s]
                    blob = (yy2 - cy) ** 2 + (xx2 - cx) ** 2 < r**2
                    shade = float(np.clip(sp_shade[lab] * boost * rng.uniform(0.9, 1.1), 0.1, 0.9))
                    img[blob] = img[blob] * shade + rng.normal(0, 6, (blob.sum(), 3))
                self.images[j] = np.clip(img, 0, 255).astype(np.uint8)
        # fixed per-location split (mirrors the leakage rule: location never crosses splits)
        cam_perm = rng.permutation(self.n_cameras)
        n_tr = int(0.6 * self.n_cameras)
        n_vd = int(0.2 * self.n_cameras)
        tr_cams = set(cam_perm[:n_tr])
        vd_cams = set(cam_perm[n_tr: n_tr + n_vd])
        self.split = np.array([
            "train" if c in tr_cams else "ood_val" if c in vd_cams else "ood_test"
            for c in self.locations
        ])
        assert not (tr_cams & vd_cams), "toy leakage"

    def frame(self):
        return {
            "images": self.images,
            "labels": self.labels,
            "locations": self.locations,
            "hours": self.hours,
            "is_night": self.is_night,
            "split": self.split,
            "n_classes": self.N_SPECIES + 1,
            "empty_label": self.EMPTY,
            "provenance": f"toy:{self.n_cameras}camsx{self.images_per_camera}imgs_s{self.img_size}",
        }


# ── Backbones ────────────────────────────────────────────────────────────────
def load_backbone(name: str, device: str):
    """name: 'open_clip:ViT-B-16' (CLIP image tower, matches the AutoFT lane) or
    'toy_cnn' (small CNN, offline). Returns (visual, preprocess, feat_dim, kind)."""
    import torch.nn as nn

    if name.startswith("open_clip:"):
        import open_clip

        tag = name.split(":", 1)[1]
        model, _, preprocess = open_clip.create_model_and_transforms(
            tag, pretrained="laion2b_s34b_b79k"
        )
        model = model.visual.eval()  # image tower only
        feat_dim = int(model.proj.shape[1]) if getattr(model, "proj", None) is not None else 512
        return model.to(device), preprocess, feat_dim, "clip"

    if name == "toy_cnn":
        model = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        return model.to(device), None, 128, "cnn"

    raise ValueError(f"unknown backbone {name}")


# ── Data acquisition: HF mirror -> local WILDS dir -> toy fallback ──────────
def acquire_data(source="auto", hf_token="", local_dir=None, train_n=2000, val_n=500,
                 img_size=224, seed=0, n_cameras=12, images_per_camera=120):
    """Returns a frame dict (uniform keys) from the best available source.

    Real-data frames carry a *subset* of decoded train/id_val/ood_val images (smoke scale);
    the full decode for card runs happens on the AWS lane. Toy frames carry everything.
    """
    import pandas as pd
    from PIL import Image

    rng = np.random.default_rng(seed)

    def _load_subset(df, root, n):
        df = df.reset_index(drop=True)
        take = min(n, len(df))
        idx = rng.choice(len(df), take, replace=False) if take < len(df) else np.arange(len(df))
        imgs = []
        for i in sorted(idx):
            p = root / df.loc[i, "filepath"]
            imgs.append(np.asarray(Image.open(p).convert("RGB").resize((img_size, img_size))))
        sub = df.loc[sorted(idx)].reset_index(drop=True)
        hours = pd.to_datetime(sub["datetime"], errors="coerce").dt.hour.to_numpy()
        return (
            np.stack(imgs), sub["y"].to_numpy(), sub["location_remapped"].to_numpy(),
            hours, ((hours < 6) | (hours >= 19)),
        )

    if source in ("auto", "hf", "local"):
        root = None
        if source in ("auto", "local") and local_dir:
            cand = Path(local_dir) / "iwildcam_v2.0"
            if (cand / "metadata.csv").exists():
                root = cand
                provenance = f"local:{cand}"
        if root is None and source in ("auto", "hf"):
            try:
                from huggingface_hub import hf_hub_download

                tgz = hf_hub_download(
                    repo_id="emmilly/iwildcam-wilds-v2", filename="iwildcam_v2.0.tar.gz",
                    repo_type="dataset", token=hf_token or None,
                )
                root = WORK_ROOT / "data" / "iwildcam_v2.0"
                if not (root / "metadata.csv").exists():
                    import tarfile

                    with tarfile.open(tgz) as tf:
                        tf.extractall(WORK_ROOT / "data", filter="data")
                provenance = "hf:emmilly/iwildcam-wilds-v2"
            except Exception as e:  # noqa: BLE001 - any failure falls through to toy
                print(f"[acquire] HF/local unavailable ({type(e).__name__}: {e}); using toy data")
        if root is not None:
            df = pd.read_csv(root / "metadata.csv")
            df["filepath"] = df["filename"].map(lambda f: f"train/{f}")
            frames = {}
            for split, n in (("train", train_n), ("id_val", val_n // 2),
                             ("ood_val", val_n), ("ood_test", 0)):
                sub = df[df["split"] == split]
                if len(sub) == 0:
                    continue
                frames[split] = _load_subset(sub, root, n)
            split_arr = np.concatenate([np.full(len(v[0]), k) for k, v in frames.items()])
            return {
                "images": np.concatenate([v[0] for v in frames.values()]),
                "labels": np.concatenate([v[1] for v in frames.values()]),
                "locations": np.concatenate([v[2] for v in frames.values()]),
                "hours": np.concatenate([v[3] for v in frames.values()]),
                "is_night": np.concatenate([v[4] for v in frames.values()]),
                "split": split_arr,
                "n_classes": 182,
                "empty_label": 0,
                "metadata": df,
                "provenance": provenance,
            }

    toy = ToyCameraTraps(n_cameras=n_cameras, images_per_camera=images_per_camera,
                         img_size=img_size, seed=seed)
    return toy.frame()


def verify_frame(frame):
    """Protocol checks: required columns, class count, and no location crossing splits."""
    df = frame.get("metadata")
    if df is not None:
        for col in ("split", "y", "location_remapped", "datetime", "location"):
            assert col in df.columns, f"metadata.csv missing column {col}"
        tr = set(df.loc[df["split"] == "train", "location_remapped"])
        for sp in ("id_val", "val", "ood_val", "test"):
            if (df["split"] == sp).any():
                overlap = tr & set(df.loc[df["split"] == sp, "location_remapped"])
                assert not overlap, f"location leakage: {len(overlap)} traps in train and {sp}"
        assert int(df["y"].max()) + 1 == frame["n_classes"], "class count mismatch"
    else:
        for a, b in (("train", "ood_val"), ("train", "ood_test"), ("ood_val", "ood_test")):
            sa, sb = frame["split"] == a, frame["split"] == b
            assert not (set(frame["locations"][sa]) & set(frame["locations"][sb])), \
                f"toy leakage between {a} and {b}"
    return True


def module_md5_source() -> str:
    return Path(__file__).read_text()
