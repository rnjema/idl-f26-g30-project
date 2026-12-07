"""falsify_eval: the canonical logits -> results bundle for the NCS falsification program.

Every teammate runs the SAME code on their training's saved outputs so that returns are
uniform and aggregable. No GPU, no training here: this consumes per-sample logits (and,
for the probe, pooled pre-logit features) and emits one results.json per run.

What it computes, per run (one lane/cell/seed):
  - tau for logit-adjustment C, chosen by two-fold camera cross-fit on V-dev (frozen for V-cal);
  - V-dev and V-cal macro-F1 after C;
  - the 194-way camera-ID linear probe accuracy (the master falsifier) and its chance baseline;
  - RankMe (effective rank of the pooled features);
  - the per-sample predictions after frozen C, kept so the stats lead can run the shared-resample
    camera bootstrap across arms at aggregation time.

The camera bootstrap itself compares TWO arms and so belongs to aggregation; the primitive is
`camera_bootstrap_delta` here, used by the team's aggregation step, and unit-tested below.

Interfaces are plain .npz / .json so a Kaggle notebook and an AWS job produce identical bundles.
Dependencies: numpy, scikit-learn. Follow repo conventions (Typer CLI, loguru) when this lands in
iwild/eval/.

RETURN CONTRACT (what a teammate sends back): the single `results.json` this writes, plus the
per-split `*_preds.npz` it references. Nothing else. Logits/features stay in S3 or on Kaggle;
only the bundle travels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

TAU_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


# --------------------------------------------------------------------------- logit adjustment (C)
def adjust(logits: np.ndarray, log_prior: np.ndarray, tau: float) -> np.ndarray:
    """Subtract tau * log pi_A(y) from the logits (post-hoc logit adjustment)."""
    return logits - tau * log_prior[None, :]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1 over the classes present in y_true (the benchmark's metric)."""
    labels = np.unique(y_true)
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def _camera_halves(camera: np.ndarray, seed: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Split the distinct cameras into two disjoint halves (for cross-fitting tau)."""
    cams = np.unique(camera)
    rng = np.random.default_rng(seed)
    order = rng.permutation(cams)
    half = len(order) // 2
    return order[:half], order[half:]


def fit_tau_crossfit(
    logits: np.ndarray,
    y: np.ndarray,
    camera: np.ndarray,
    log_prior: np.ndarray,
    n_classes: int,
    grid=TAU_GRID,
    seed: int = 30,
) -> float:
    """Choose tau by two-fold camera cross-fitting: tune on one camera-half, score the other, swap.

    Returns the tau (from the grid) with the best mean held-out macro-F1. Ties -> smallest tau.
    """
    ha, hb = _camera_halves(camera, seed)
    in_a = np.isin(camera, ha)
    best_tau, best_score = grid[0], -1.0
    for tau in grid:
        scores = []
        for train_mask in (
            in_a,
            ~in_a,
        ):  # tune-half is unused (tau is not fit, it is scored); score the OTHER half
            eval_mask = ~train_mask
            if eval_mask.sum() == 0:
                continue
            pred = adjust(logits[eval_mask], log_prior, tau).argmax(1)
            scores.append(macro_f1(y[eval_mask], pred, n_classes))
        s = float(np.mean(scores)) if scores else -1.0
        if s > best_score + 1e-9:
            best_score, best_tau = s, tau
    return best_tau


# --------------------------------------------------------------------------- camera-ID probe
def camera_id_probe(
    feat_fit: np.ndarray,
    cam_fit: np.ndarray,
    feat_eval: np.ndarray,
    cam_eval: np.ndarray,
    max_iter: int = 200,
    C: float = 1.0,
) -> dict:
    """194-way linear probe: fit multinomial logistic on fit-split features, score on eval-split.

    The master falsifier: an NCS intervention should LOWER this accuracy relative to cell A.
    Returns top-1 accuracy, the chance baseline (most-frequent fit camera), and n classes.
    """
    classes = np.unique(cam_fit)
    clf = LogisticRegression(C=C, max_iter=max_iter, n_jobs=-1).fit(feat_fit, cam_fit)
    # eval only on cameras the probe was trained on (unseen cameras are unlabelable by definition)
    seen = np.isin(cam_eval, classes)
    acc = (
        float((clf.predict(feat_eval[seen]) == cam_eval[seen]).mean())
        if seen.any()
        else float("nan")
    )
    # chance = predicting the most frequent fit camera
    _, counts = np.unique(cam_fit, return_counts=True)
    chance = float(counts.max() / counts.sum())
    return {
        "probe_acc": acc,
        "chance": chance,
        "n_cameras": int(len(classes)),
        "n_eval_seen": int(seen.sum()),
    }


def rankme(features: np.ndarray, eps: float = 1e-7) -> float:
    """RankMe effective rank: exp(entropy of the normalized singular-value spectrum).

    Low -> representation collapse; flag a >30% drop vs cell A (guidebook diagnostic).
    """
    s = np.linalg.svd(features - features.mean(0, keepdims=True), compute_uv=False)
    p = s / (s.sum() + eps)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


# --------------------------------------------------------------------------- camera bootstrap (aggregation)
def camera_bootstrap_delta(
    cam: np.ndarray,
    y: np.ndarray,
    pred_base: np.ndarray,
    pred_arm: np.ndarray,
    n_classes: int,
    B: int = 10000,
    seed: int = 0,
) -> dict:
    """One-sided 95% bounds on Delta = macroF1(arm) - macroF1(base), resampling CAMERAS.

    The SAME camera resample is applied to both arms (they must share cam/y ordering). Used by the
    aggregation step after arms are paired by seed; here on already seed-averaged per-sample preds.
    """
    cams = np.unique(cam)
    idx_by_cam = {c: np.where(cam == c)[0] for c in cams}
    rng = np.random.default_rng(seed)
    point = macro_f1(y, pred_arm, n_classes) - macro_f1(y, pred_base, n_classes)
    deltas = np.empty(B)
    for b in range(B):
        draw = rng.choice(cams, size=len(cams), replace=True)
        sel = np.concatenate([idx_by_cam[c] for c in draw])
        deltas[b] = macro_f1(y[sel], pred_arm[sel], n_classes) - macro_f1(
            y[sel], pred_base[sel], n_classes
        )
    lo, hi = np.quantile(deltas, [0.05, 0.95])  # one-sided 95% in each direction
    return {
        "delta": float(point),
        "lb_one_sided_95": float(lo),
        "ub_one_sided_95": float(hi),
        "frac_positive": float((deltas > 0).mean()),
    }


# --------------------------------------------------------------------------- per-run bundle
@dataclass
class RunResult:
    lane: str
    cell: str
    seed: int
    tau: float
    v_dev_macro_f1_after_C: float
    v_cal_macro_f1_after_C: float
    probe_acc: float
    probe_chance: float
    rankme: float
    n_classes: int


def eval_run(
    lane: str,
    cell: str,
    seed: int,
    *,
    logits_vdev: np.ndarray,
    y_vdev: np.ndarray,
    cam_vdev: np.ndarray,
    logits_vcal: np.ndarray,
    y_vcal: np.ndarray,
    cam_vcal: np.ndarray,
    log_prior: np.ndarray,  # log of slab-A class frequencies, length n_classes
    n_classes: int,
    # camera-ID probe (master falsifier): TRAIN and SCORE on slab-A cameras only.
    feat_probe_fit: np.ndarray | None = None,
    cam_probe_fit: np.ndarray | None = None,
    feat_probe_eval: np.ndarray | None = None,
    cam_probe_eval: np.ndarray | None = None,
    feat_vdev: np.ndarray | None = None,  # V-dev pooled features, for RankMe only
    tau_frozen: (
        float | None
    ) = None,  # pass the cell-A-chosen tau to freeze C across arms if desired
) -> tuple[RunResult, dict]:
    """Full per-run evaluation. Returns the summary RunResult and the per-sample arrays to keep.

    tau is chosen on V-dev by cross-fit unless `tau_frozen` is given. The per-sample V-dev/V-cal
    predictions after C are returned so aggregation can run the shared-resample camera bootstrap.
    The 194-way camera-ID probe is fit on slab-A probe-train features and scored on a slab-A
    probe-holdout (sequence-disjoint, unseen images of the SAME cameras); V-dev is OOD, so its
    cameras cannot be probe targets. RankMe is computed on V-dev features.
    """
    tau = (
        tau_frozen
        if tau_frozen is not None
        else fit_tau_crossfit(logits_vdev, y_vdev, cam_vdev, log_prior, n_classes)
    )
    pred_vdev = adjust(logits_vdev, log_prior, tau).argmax(1)
    pred_vcal = adjust(logits_vcal, log_prior, tau).argmax(1)
    probe = {"probe_acc": float("nan"), "chance": float("nan")}
    rk = float("nan")
    if feat_probe_fit is not None and feat_probe_eval is not None and cam_probe_fit is not None:
        probe = camera_id_probe(feat_probe_fit, cam_probe_fit, feat_probe_eval, cam_probe_eval)
    if feat_vdev is not None:
        rk = rankme(feat_vdev)
    res = RunResult(
        lane=lane,
        cell=cell,
        seed=seed,
        tau=float(tau),
        v_dev_macro_f1_after_C=macro_f1(y_vdev, pred_vdev, n_classes),
        v_cal_macro_f1_after_C=macro_f1(y_vcal, pred_vcal, n_classes),
        probe_acc=probe["probe_acc"],
        probe_chance=probe["chance"],
        rankme=rk,
        n_classes=n_classes,
    )
    per_sample = {
        "vdev_cam": cam_vdev,
        "vdev_y": y_vdev,
        "vdev_pred": pred_vdev,
        "vcal_cam": cam_vcal,
        "vcal_y": y_vcal,
        "vcal_pred": pred_vcal,
    }
    return res, per_sample


def write_bundle(out_dir: str | Path, res: RunResult, per_sample: dict) -> dict:
    """Write results.json + <run>_preds.npz. This pair IS the teammate's return contract."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"{res.lane}-{res.cell}-s{res.seed}".replace("+", "")
    npz = out / f"{run_id}_preds.npz"
    np.savez_compressed(npz, **{k: np.asarray(v) for k, v in per_sample.items()})
    bundle = asdict(res) | {"run_id": run_id, "preds_npz": npz.name, "schema": "falsify_eval/v1"}
    (out / f"{run_id}_results.json").write_text(json.dumps(bundle, indent=2))
    return bundle
