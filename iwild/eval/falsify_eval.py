"""falsify_eval: the canonical logits -> results bundle for the NCS falsification program.

Ported from reports/ascollab/scaffold/falsify_eval.py into the iwild package with the public
function names, semantics, and the .npz/.json return contract unchanged. The statistical
protocol this implements is Compendium Section 8 (reports/ascollab/ascollab_compendium.md):
two-fold camera cross-fit tau on V-dev, macro-F1 after logit adjustment C, the 194-way
camera-ID linear probe (the master falsifier), RankMe, and the camera-cluster bootstrap
primitive used by the stats lead's shared-resample aggregation.

Every teammate runs the SAME code on their training's saved outputs so that returns are
uniform and aggregable. No GPU, no training here: this consumes per-sample logits (and,
for the probe, pooled pre-logit features) and emits one results.json per run.

RETURN CONTRACT (what a teammate sends back): the single `results.json` that `write_bundle`
writes, plus the per-split `*_preds.npz` it references. Nothing else. Logits/features stay
in S3 or on Kaggle; only the bundle travels.

Sections below the scaffold port (marked "aggregation extensions") implement the stats
lead's side of Compendium Section 8: theta_eff from the cell-A noise floor (8.1), the
shared-resample multi-seed camera bootstrap (8.2), and the PASS/FAIL/INCONCLUSIVE decision
readouts (8.2). They are new code, verified against the scaffold primitive in
iwild/eval/selftest.py.

Dependencies: numpy, scikit-learn.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

TAU_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)

RESULTS_SCHEMA = "falsify_eval/v1"
AGGREGATE_SCHEMA = "falsify_eval/aggregate-v1"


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
    bundle = asdict(res) | {"run_id": run_id, "preds_npz": npz.name, "schema": RESULTS_SCHEMA}
    (out / f"{run_id}_results.json").write_text(json.dumps(bundle, indent=2))
    return bundle


# --------------------------------------------------------------------------- npz -> bundle glue
INPUT_REQUIRED = (
    "logits_vdev",
    "y_vdev",
    "cam_vdev",
    "logits_vcal",
    "y_vcal",
    "cam_vcal",
    "log_prior",
)
INPUT_OPTIONAL = (
    "feat_probe_fit",
    "cam_probe_fit",
    "feat_probe_eval",
    "cam_probe_eval",
    "feat_vdev",
)


def run_from_npz(
    input_npz: str | Path,
    lane: str,
    cell: str,
    seed: int,
    out_dir: str | Path,
    tau_frozen: float | None = None,
    n_classes: int | None = None,
) -> dict:
    """Load a run's saved arrays from one .npz and write the results bundle.

    Input schema (keys of the .npz): the required arrays in INPUT_REQUIRED plus any of
    INPUT_OPTIONAL. n_classes defaults to logits_vdev.shape[1]. Returns the bundle dict that
    write_bundle wrote to <out_dir>/<run_id>_results.json.
    """
    data = np.load(input_npz)
    missing = [k for k in INPUT_REQUIRED if k not in data.files]
    if missing:
        raise ValueError(f"{input_npz}: missing required keys {missing}")
    logits_vdev, logits_vcal = data["logits_vdev"], data["logits_vcal"]
    if logits_vdev.ndim != 2 or logits_vcal.ndim != 2:
        raise ValueError("logits_vdev/logits_vcal must be 2-D (n_samples, n_classes)")
    n_cls = int(logits_vdev.shape[1]) if n_classes is None else int(n_classes)
    for name, logits in (("vdev", logits_vdev), ("vcal", logits_vcal)):
        if logits.shape[1] != n_cls:
            raise ValueError(f"logits_{name} has {logits.shape[1]} classes, expected {n_cls}")
        if data[f"y_{name}"].shape != (logits.shape[0],):
            raise ValueError(f"y_{name} must have one label per row of logits_{name}")
        if data[f"cam_{name}"].shape != (logits.shape[0],):
            raise ValueError(f"cam_{name} must have one camera per row of logits_{name}")
    log_prior = data["log_prior"]
    if log_prior.shape != (n_cls,):
        raise ValueError(f"log_prior must have length {n_cls}, got {log_prior.shape}")
    if not (np.isfinite(logits_vdev).all() and np.isfinite(logits_vcal).all()):
        raise ValueError("logits contain non-finite values")
    res, per_sample = eval_run(
        lane,
        cell,
        seed,
        logits_vdev=logits_vdev,
        y_vdev=data["y_vdev"],
        cam_vdev=data["cam_vdev"],
        logits_vcal=logits_vcal,
        y_vcal=data["y_vcal"],
        cam_vcal=data["cam_vcal"],
        log_prior=log_prior,
        n_classes=n_cls,
        feat_probe_fit=data["feat_probe_fit"] if "feat_probe_fit" in data.files else None,
        cam_probe_fit=data["cam_probe_fit"] if "cam_probe_fit" in data.files else None,
        feat_probe_eval=data["feat_probe_eval"] if "feat_probe_eval" in data.files else None,
        cam_probe_eval=data["cam_probe_eval"] if "cam_probe_eval" in data.files else None,
        feat_vdev=data["feat_vdev"] if "feat_vdev" in data.files else None,
        tau_frozen=tau_frozen,
    )
    return write_bundle(out_dir, res, per_sample)


# --------------------------------------------------------------------------- aggregation extensions
# Everything below is the stats lead's side of Compendium Section 8. It is new code (not part of
# the scaffold port above) and is verified against the scaffold primitive in selftest.py.
def theta_eff_from_aa(
    v_dev_scores: list[float] | np.ndarray,
    theta_declared: float = 1.0,
    s_floor: float = 0.30,
) -> dict:
    """Noise floor -> threshold, Compendium Section 8.1 (card X0).

    s = sample SD of the cell-A V-dev macro-F1 values after C, floored at s_floor (six runs
    cannot certify less); SE_AA = s * sqrt(2/3) (unpaired, conservative);
    theta_eff = max(theta_declared, 2 * SE_AA).
    """
    scores = np.asarray(list(v_dev_scores), dtype=float)
    if scores.size < 2:
        raise ValueError("theta_eff_from_aa needs at least two cell-A V-dev scores")
    s_raw = float(scores.std(ddof=1))
    s = max(s_raw, s_floor)
    se_aa = s * float(np.sqrt(2.0 / 3.0))
    return {
        "n_seeds": int(scores.size),
        "v_dev_scores": [float(v) for v in scores],
        "s_raw": s_raw,
        "s": s,
        "s_floor": s_floor,
        "se_aa": se_aa,
        "theta_declared": theta_declared,
        "theta_eff": max(theta_declared, 2.0 * se_aa),
    }


def _per_camera_counts(
    cam_idx: np.ndarray, y: np.ndarray, preds: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-camera per-class (tp, fp, fn) counts for each seed row of preds (S, n)."""
    n_seeds = preds.shape[0]
    n_cams = int(cam_idx.max()) + 1
    tp = np.zeros((n_seeds, n_cams, n_classes))
    fp = np.zeros((n_seeds, n_cams, n_classes))
    fn = np.zeros((n_seeds, n_cams, n_classes))
    for s in range(n_seeds):
        correct = preds[s] == y
        np.add.at(tp[s], (cam_idx[correct], y[correct]), 1)
        np.add.at(fp[s], (cam_idx[~correct], preds[s][~correct]), 1)
        np.add.at(fn[s], (cam_idx[~correct], y[~correct]), 1)
    return tp, fp, fn


def _shared_resample_deltas(
    cam: np.ndarray,
    y: np.ndarray,
    preds_base: np.ndarray,
    preds_arm: np.ndarray,
    n_classes: int,
    B: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-resample seed-mean Delta for B camera draws; the SAME draw serves every arm and seed.

    Returns (deltas, per_seed_point): deltas[b] = mean_s macroF1(arm_s | draw_b) -
    mean_s macroF1(base_s | draw_b); per_seed_point[s] = macroF1(arm_s) - macroF1(base_s) on the
    full eval set (sklearn, consistent with the per-run results.json numbers). Macro-F1 here is
    computed from per-camera class counts, which is exact: a resample's per-class TP/FP/FN are the
    draw-weighted sums of per-camera counts, and a class is present iff its resample support
    (TP + FN, prediction-independent) is positive. Draws use the scaffold's rng sequence, so with
    one seed this reduces exactly to camera_bootstrap_delta.
    """
    cams = np.unique(cam)
    cam_idx = np.searchsorted(cams, cam)
    n_cams = len(cams)
    support = np.zeros((n_cams, n_classes))
    np.add.at(support, (cam_idx, y), 1)
    counts_base = _per_camera_counts(cam_idx, y, preds_base, n_classes)
    counts_arm = _per_camera_counts(cam_idx, y, preds_arm, n_classes)
    per_seed_point = np.array(
        [
            macro_f1(y, preds_arm[s], n_classes) - macro_f1(y, preds_base[s], n_classes)
            for s in range(preds_arm.shape[0])
        ]
    )

    def _macro_f1_all_seeds(counts: tuple[np.ndarray, ...], w: np.ndarray) -> np.ndarray:
        tp, fp, fn = (np.einsum("c,sck->sk", w, arr) for arr in counts)
        present = (w @ support) > 0
        denom = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=present[None, :])
        return f1[:, present].sum(axis=1) / present.sum()

    rng = np.random.default_rng(seed)
    deltas = np.empty(B)
    for b in range(B):
        draw = rng.choice(cams, size=n_cams, replace=True)
        w = np.bincount(np.searchsorted(cams, draw), minlength=n_cams).astype(float)
        deltas[b] = (
            _macro_f1_all_seeds(counts_arm, w).mean() - _macro_f1_all_seeds(counts_base, w).mean()
        )
    return deltas, per_seed_point


def camera_bootstrap_delta_seeded(
    cam: np.ndarray,
    y: np.ndarray,
    preds_base: np.ndarray,
    preds_arm: np.ndarray,
    n_classes: int,
    B: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Shared-resample camera-cluster bootstrap on the SEED-MEAN Delta (Compendium Section 8.2).

    preds_base / preds_arm are (n_seeds, n_samples) per-sample predictions after frozen C, paired
    by seed (row s of each is the same seed) and sharing cam/y ordering across arms and seeds.
    Each of the B camera resamples is applied to every arm and every seed, giving one-sided
    bounds on the seed-mean Delta. With a single seed this is camera_bootstrap_delta exactly.
    Use alpha = 0.025 for the stage-2 primaries (97.5% one-sided bounds, Section 8.3).
    """
    cam, y = np.asarray(cam), np.asarray(y)
    preds_base = np.atleast_2d(np.asarray(preds_base))
    preds_arm = np.atleast_2d(np.asarray(preds_arm))
    if preds_base.shape != preds_arm.shape:
        raise ValueError(f"arm shapes differ: {preds_base.shape} vs {preds_arm.shape}")
    if preds_base.shape[1] != cam.shape[0] or y.shape[0] != cam.shape[0]:
        raise ValueError("preds columns must match cam/y length")
    deltas, per_seed_point = _shared_resample_deltas(
        cam, y, preds_base, preds_arm, n_classes, B, seed
    )
    lo, hi = np.quantile(deltas, [alpha, 1.0 - alpha])
    return {
        "delta": float(per_seed_point.mean()),
        "per_seed_delta": [float(d) for d in per_seed_point],
        "n_seeds_positive": int((per_seed_point > 0).sum()),
        "lb_one_sided": float(lo),
        "ub_one_sided": float(hi),
        "frac_positive": float((deltas > 0).mean()),
        "n_seeds": int(preds_base.shape[0]),
        "B": int(B),
        "alpha": float(alpha),
        "seed": int(seed),
        "n_cameras": int(len(np.unique(cam))),
        "n_samples": int(cam.shape[0]),
    }


def superiority_readout(
    delta_hat_dev: float,
    lb_dev: float,
    ub_dev: float,
    seed_deltas_dev: list[float],
    delta_hat_cal: float,
    seed_deltas_cal: list[float],
    theta_eff: float,
    min_cal_positive: int = 2,
) -> dict:
    """Superiority decision rule, Compendium Section 8.2 (S1).

    PASS: Delta_hat_dev >= theta_eff, one-sided 95% camera lower bound > 0, Delta_s > 0 in all
    seeds, and V-cal confirms: Delta_hat_cal >= theta_eff/2 with at least min_cal_positive of the
    seed deltas positive (tau frozen from V-dev). FAIL: the one-sided 95% camera upper bound is
    below theta_eff. INCONCLUSIVE: everything else. Escalation (pre-registered, once, to n = 5)
    is indicated when Delta_hat_dev >= theta_eff/2.
    """
    all_dev_positive = all(d > 0 for d in seed_deltas_dev)
    n_cal_positive = sum(d > 0 for d in seed_deltas_cal)
    dev_pass = delta_hat_dev >= theta_eff and lb_dev > 0 and all_dev_positive
    cal_confirm = delta_hat_cal >= theta_eff / 2 and n_cal_positive >= min_cal_positive
    if dev_pass and cal_confirm:
        verdict = "PASS"
    elif ub_dev < theta_eff:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "rule": "superiority (Compendium 8.2)",
        "verdict": verdict,
        "theta_eff": theta_eff,
        "delta_hat_dev": delta_hat_dev,
        "lb_dev": lb_dev,
        "ub_dev": ub_dev,
        "dev_pass": dev_pass,
        "all_dev_seeds_positive": all_dev_positive,
        "delta_hat_cal": delta_hat_cal,
        "cal_confirm": cal_confirm,
        "n_cal_seeds_positive": int(n_cal_positive),
        "min_cal_positive": min_cal_positive,
        "escalation_indicated": bool(delta_hat_dev >= theta_eff / 2),
    }


def noninferiority_readout(lb: float, ub: float, theta_ni: float) -> dict:
    """Non-inferiority decision rule, Compendium Section 8.2 (S2, the efficiency claim).

    theta_NI = max(0.5, 2 * SE_AA). PASS if the one-sided 95% lower bound of
    Delta = (A+L+R) - (U+R+A) exceeds -theta_NI; FAIL if the upper bound is below -theta_NI;
    otherwise inconclusive.
    """
    if lb > -theta_ni:
        verdict = "PASS"
    elif ub < -theta_ni:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "rule": "non-inferiority (Compendium 8.2)",
        "verdict": verdict,
        "theta_ni": theta_ni,
        "lb": lb,
        "ub": ub,
    }
