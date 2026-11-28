"""Built-in self-checks for iwild.eval (no GPU, no dataset, seconds to run).

The scaffold (reports/ascollab/scaffold/falsify_eval.py) says its bootstrap primitive is
"unit-tested below" but ships no tests; these are them, plus checks for the aggregation
extensions. Run with: python -m iwild.eval.evaluate self-test

Every check is a plain assert on synthetic data with known answers. The strongest checks:
  - fit_tau_crossfit recovers a constructed tau exactly (imbalance that adjustment fixes);
  - camera_bootstrap_delta negates exactly under arm/base swap (proof the SAME resample is
    applied to both arms);
  - camera_bootstrap_delta_seeded with one seed reproduces the scaffold primitive, and its
    per-camera-count fast path matches a slow sklearn per-resample reference to fp tolerance.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from iwild.eval import falsify_eval as fe

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


def _toy_split(rng, n_cams, per_cam, n_classes, cam_offset=0):
    """Random logits/labels/cameras with every class present in every camera."""
    cams = np.repeat(np.arange(n_cams) + cam_offset, per_cam)
    y = np.tile(np.arange(n_classes), (n_cams * per_cam) // n_classes + 1)[: len(cams)]
    logits = rng.normal(size=(len(cams), n_classes)) + 2.0 * np.eye(n_classes)[y]
    return logits, y, cams


# --------------------------------------------------------------------------- scaffold port checks
@check
def adjust_subtracts_tau_times_log_prior():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 7))
    log_prior = rng.normal(size=7)
    out = fe.adjust(logits, log_prior, 0.75)
    assert np.allclose(out, logits - 0.75 * log_prior[None, :])
    assert np.array_equal(fe.adjust(logits, log_prior, 0.0), logits)


@check
def macro_f1_matches_sklearn_and_ignores_absent_classes():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, size=300)
    pred = rng.integers(0, 8, size=300)  # predictions may name classes absent from y
    want = float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))
    assert fe.macro_f1(y, pred, 8) == want
    assert fe.macro_f1(y, y.copy(), 5) == 1.0


@check
def camera_halves_disjoint_covering_deterministic():
    cams = np.arange(16) * 7 + 3  # non-contiguous camera IDs, as in metadata.csv
    ha, hb = fe._camera_halves(cams, seed=30)
    assert len(ha) == 8 and len(hb) == 8
    assert set(ha).isdisjoint(hb) and set(ha) | set(hb) == set(cams)
    assert np.array_equal(ha, fe._camera_halves(cams, seed=30)[0])
    ha15, hb15 = fe._camera_halves(cams[:15], seed=30)
    assert len(ha15) == 7 and len(hb15) == 8  # odd count: floor to the first half


@check
def fit_tau_crossfit_recovers_constructed_tau():
    # 4 cameras x 100 images, 10% class 1. logits always score class 0 at 1.0; class 1 sits at
    # 0.2. log_prior = log([0.9, 0.1]) makes tau = 0.5 the exact separator: class-1 samples flip
    # to class 1 (0.2 + 0.5 * log 9 > 1.0 - 0.5 * log 0.9) while class-0 samples do not.
    per_cam, n_cams = 100, 4
    cams = np.repeat(np.arange(n_cams), per_cam)
    y = np.tile(np.array([0] * 90 + [1] * 10), n_cams)
    logits = np.stack([np.ones(len(y)), np.where(y == 1, 0.2, -0.2)], axis=1)
    log_prior = np.log([0.9, 0.1])
    tau = fe.fit_tau_crossfit(logits, y, cams, log_prior, 2)
    assert tau == 0.5, f"expected tau 0.5, got {tau}"
    # and the cross-fitted score at the chosen tau beats tau = 0 on the full V-dev
    f1_adj = fe.macro_f1(y, fe.adjust(logits, log_prior, tau).argmax(1), 2)
    f1_raw = fe.macro_f1(y, logits.argmax(1), 2)
    assert f1_adj == 1.0 and f1_raw < 0.6


@check
def fit_tau_crossfit_ties_go_to_smallest_tau():
    # logits dominate any adjustment, so every grid tau scores identically -> tie -> tau = 0.0
    rng = np.random.default_rng(2)
    logits, y, cams = _toy_split(rng, n_cams=6, per_cam=20, n_classes=4)
    logits = logits * 1e6
    tau = fe.fit_tau_crossfit(logits, y, cams, np.zeros(4), 4)
    assert tau == 0.0
    assert tau in fe.TAU_GRID


@check
def camera_id_probe_separable_chance_and_unseen():
    rng = np.random.default_rng(3)
    n_per, d = 40, 12

    def _feats(cams_arr, scale=0.01):
        out = rng.normal(scale=scale, size=(len(cams_arr), d))
        seen = cams_arr < 3
        out[seen, :3] += 5.0 * np.eye(3)[cams_arr[seen]]
        return out

    cam_fit = np.repeat(np.arange(3), n_per)
    feat_fit = _feats(cam_fit)
    cam_eval = np.concatenate([np.repeat(np.arange(3), 10), np.full(10, 99)])  # cam 99 unseen
    feat_eval = _feats(cam_eval)
    out = fe.camera_id_probe(feat_fit, cam_fit, feat_eval, cam_eval)
    assert out["probe_acc"] == 1.0
    assert out["chance"] == 1.0 / 3.0
    assert out["n_cameras"] == 3 and out["n_eval_seen"] == 30  # unseen camera excluded
    lost = fe.camera_id_probe(feat_fit, cam_fit, feat_eval[-10:], cam_eval[-10:])
    assert np.isnan(lost["probe_acc"]) and lost["n_eval_seen"] == 0


@check
def rankme_orthonormal_and_collapsed():
    d, reps = 10, 30
    eye = np.eye(d)
    feats = np.tile(eye, (reps, 1))  # centered eye(d) has d - 1 equal singular values
    assert abs(fe.rankme(feats) - (d - 1)) < 1e-6
    assert abs(fe.rankme(np.ones((50, 7))) - 1.0) < 1e-9  # total collapse -> rank 1
    rng = np.random.default_rng(4)
    wide = fe.rankme(rng.normal(size=(500, 50)))
    assert 10.0 < wide < 50.0


@check
def camera_bootstrap_identical_preds_give_zero():
    rng = np.random.default_rng(5)
    _, y, cams = _toy_split(rng, n_cams=8, per_cam=30, n_classes=4)
    pred = rng.integers(0, 4, size=len(y))
    out = fe.camera_bootstrap_delta(cams, y, pred, pred.copy(), 4, B=200, seed=1)
    assert out["delta"] == 0.0
    assert out["lb_one_sided_95"] == 0.0 and out["ub_one_sided_95"] == 0.0
    assert out["frac_positive"] == 0.0


@check
def camera_bootstrap_same_resample_for_both_arms():
    # swapping the arms must negate every resample's delta: only possible if both arms see the
    # SAME camera draws. Checks point estimate, both bounds, and determinism.
    rng = np.random.default_rng(6)
    _, y, cams = _toy_split(rng, n_cams=8, per_cam=40, n_classes=4)
    pa = rng.integers(0, 4, size=len(y))
    pb = y.copy()
    flip = rng.random(len(y)) < 0.3
    pb[flip] = (pb[flip] + 1) % 4
    ab = fe.camera_bootstrap_delta(cams, y, pb, pa, 4, B=500, seed=7)
    ba = fe.camera_bootstrap_delta(cams, y, pa, pb, 4, B=500, seed=7)
    assert ab["delta"] == -ba["delta"]
    assert abs(ab["lb_one_sided_95"] + ba["ub_one_sided_95"]) < 1e-12
    assert abs(ab["ub_one_sided_95"] + ba["lb_one_sided_95"]) < 1e-12
    again = fe.camera_bootstrap_delta(cams, y, pb, pa, 4, B=500, seed=7)
    assert again == ab


@check
def camera_bootstrap_detects_a_real_gain():
    rng = np.random.default_rng(8)
    _, y, cams = _toy_split(rng, n_cams=8, per_cam=50, n_classes=4)
    base = y.copy()
    flip = rng.random(len(y)) < 0.5
    base[flip] = (base[flip] + 1) % 4  # base accuracy ~0.5
    out = fe.camera_bootstrap_delta(cams, y, base, y.copy(), 4, B=1000, seed=9)
    assert out["delta"] > 0.3 and out["lb_one_sided_95"] > 0.0
    assert out["frac_positive"] == 1.0


# --------------------------------------------------------------------------- bundle round trip
@check
def eval_run_write_bundle_round_trip():
    rng = np.random.default_rng(10)
    n_classes = 5
    logits_vdev, y_vdev, cam_vdev = _toy_split(rng, 6, 25, n_classes)
    logits_vcal, y_vcal, cam_vcal = _toy_split(rng, 4, 20, n_classes, cam_offset=100)
    log_prior = np.log(np.bincount(y_vdev, minlength=n_classes) / len(y_vdev))
    feat_probe_fit = rng.normal(size=(60, 8))
    cam_probe_fit = np.repeat(np.arange(6), 10)
    feat_probe_eval = rng.normal(size=(30, 8))
    cam_probe_eval = np.repeat(np.arange(6), 5)
    res, per_sample = fe.eval_run(
        "L1",
        "A+L+R",
        3,
        logits_vdev=logits_vdev,
        y_vdev=y_vdev,
        cam_vdev=cam_vdev,
        logits_vcal=logits_vcal,
        y_vcal=y_vcal,
        cam_vcal=cam_vcal,
        log_prior=log_prior,
        n_classes=n_classes,
        feat_probe_fit=feat_probe_fit,
        cam_probe_fit=cam_probe_fit,
        feat_probe_eval=feat_probe_eval,
        cam_probe_eval=cam_probe_eval,
        feat_vdev=rng.normal(size=(len(y_vdev), 8)),
    )
    assert set(per_sample) == {
        "vdev_cam",
        "vdev_y",
        "vdev_pred",
        "vcal_cam",
        "vcal_y",
        "vcal_pred",
    }
    assert res.tau in fe.TAU_GRID and res.n_classes == n_classes
    assert np.isfinite(res.probe_acc) and 0.0 < res.probe_chance <= 1.0
    assert np.isfinite(res.rankme)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = fe.write_bundle(tmp, res, per_sample)
        assert bundle["schema"] == "falsify_eval/v1"
        assert bundle["run_id"] == "L1-ALR-s3"  # '+' stripped from the cell name
        import json

        loaded = json.loads((Path(tmp) / "L1-ALR-s3_results.json").read_text())
        assert loaded == bundle
        npz = np.load(Path(tmp) / loaded["preds_npz"])
        assert set(npz.files) == set(per_sample)
        want_pred = fe.adjust(logits_vdev, log_prior, res.tau).argmax(1)
        assert np.array_equal(npz["vdev_pred"], want_pred)
        assert np.array_equal(npz["vcal_cam"], cam_vcal)
        want_f1 = fe.macro_f1(y_vdev, want_pred, n_classes)
        assert abs(loaded["v_dev_macro_f1_after_C"] - want_f1) < 1e-12


@check
def eval_run_respects_frozen_tau():
    rng = np.random.default_rng(11)
    logits_vdev, y_vdev, cam_vdev = _toy_split(rng, 4, 20, 3)
    logits_vcal, y_vcal, cam_vcal = _toy_split(rng, 4, 20, 3, cam_offset=50)
    res, _ = fe.eval_run(
        "L2",
        "A",
        0,
        logits_vdev=logits_vdev,
        y_vdev=y_vdev,
        cam_vdev=cam_vdev,
        logits_vcal=logits_vcal,
        y_vcal=y_vcal,
        cam_vcal=cam_vcal,
        log_prior=np.zeros(3),
        n_classes=3,
        tau_frozen=1.25,
    )
    assert res.tau == 1.25


@check
def run_from_npz_end_to_end():
    rng = np.random.default_rng(12)
    logits_vdev, y_vdev, cam_vdev = _toy_split(rng, 6, 25, 5)
    logits_vcal, y_vcal, cam_vcal = _toy_split(rng, 4, 20, 5, cam_offset=200)
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "run_inputs.npz"
        np.savez_compressed(
            inp,
            logits_vdev=logits_vdev,
            y_vdev=y_vdev,
            cam_vdev=cam_vdev,
            logits_vcal=logits_vcal,
            y_vcal=y_vcal,
            cam_vcal=cam_vcal,
            log_prior=np.log(np.bincount(y_vdev, minlength=5) / len(y_vdev)),
        )
        bundle = fe.run_from_npz(inp, "L3", "A+L", 1, Path(tmp) / "out")
        assert bundle["run_id"] == "L3-AL-s1" and bundle["n_classes"] == 5
        assert (Path(tmp) / "out" / "L3-AL-s1_preds.npz").exists()
        try:
            np.savez_compressed(Path(tmp) / "bad.npz", logits_vdev=logits_vdev)
            fe.run_from_npz(Path(tmp) / "bad.npz", "L3", "A+L", 1, Path(tmp) / "out")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for missing keys")


# --------------------------------------------------------------------------- aggregation extensions
@check
def theta_eff_floor_and_formula():
    out = fe.theta_eff_from_aa([0.40, 0.41, 0.39, 0.42, 0.40, 0.38], theta_declared=1.0)
    assert out["s"] == 0.30 and out["s_raw"] < 0.30  # floored: six runs cannot certify less
    assert abs(out["se_aa"] - 0.30 * np.sqrt(2 / 3)) < 1e-12
    assert out["theta_eff"] == 1.0  # 2 * SE_AA < theta_declared
    wide = fe.theta_eff_from_aa([0.0, 1.5, 0.0, 1.5, 0.0, 1.5], theta_declared=1.0)
    s_expect = float(np.std([0.0, 1.5] * 3, ddof=1))
    assert abs(wide["theta_eff"] - max(1.0, 2 * s_expect * np.sqrt(2 / 3))) < 1e-12
    assert wide["theta_eff"] > 1.0


def _slow_seeded_deltas(cam, y, preds_base, preds_arm, n_classes, B, seed):
    """Reference: the scaffold's loop, extended to average over seed rows inside each draw."""
    cams = np.unique(cam)
    idx_by_cam = {c: np.where(cam == c)[0] for c in cams}
    rng = np.random.default_rng(seed)
    deltas = np.empty(B)
    for b in range(B):
        draw = rng.choice(cams, size=len(cams), replace=True)
        sel = np.concatenate([idx_by_cam[c] for c in draw])
        arm = np.mean(
            [fe.macro_f1(y[sel], preds_arm[s][sel], n_classes) for s in range(preds_arm.shape[0])]
        )
        base = np.mean(
            [
                fe.macro_f1(y[sel], preds_base[s][sel], n_classes)
                for s in range(preds_base.shape[0])
            ]
        )
        deltas[b] = arm - base
    return deltas


@check
def seeded_bootstrap_single_seed_equals_scaffold():
    rng = np.random.default_rng(13)
    _, y, cams = _toy_split(rng, n_cams=8, per_cam=40, n_classes=4)
    pa = rng.integers(0, 4, size=len(y))
    pb = y.copy()
    flip = rng.random(len(y)) < 0.4
    pb[flip] = (pb[flip] + 1) % 4
    slow = fe.camera_bootstrap_delta(cams, y, pb, pa, 4, B=500, seed=11)
    fast = fe.camera_bootstrap_delta_seeded(cams, y, pb[None, :], pa[None, :], 4, B=500, seed=11)
    assert abs(fast["delta"] - slow["delta"]) < 1e-12
    assert abs(fast["lb_one_sided"] - slow["lb_one_sided_95"]) < 1e-12
    assert abs(fast["ub_one_sided"] - slow["ub_one_sided_95"]) < 1e-12
    assert abs(fast["frac_positive"] - slow["frac_positive"]) < 1e-12


@check
def seeded_bootstrap_matches_slow_reference_multi_seed():
    rng = np.random.default_rng(14)
    _, y, cams = _toy_split(rng, n_cams=8, per_cam=40, n_classes=4)
    preds_arm = rng.integers(0, 4, size=(3, len(y)))
    preds_base = rng.integers(0, 4, size=(3, len(y)))
    deltas, per_seed_point = fe._shared_resample_deltas(
        cams, y, preds_base, preds_arm, 4, B=300, seed=21
    )
    want = _slow_seeded_deltas(cams, y, preds_base, preds_arm, 4, B=300, seed=21)
    assert np.allclose(deltas, want, rtol=1e-9, atol=1e-12)
    want_point = np.array(
        [fe.macro_f1(y, preds_arm[s], 4) - fe.macro_f1(y, preds_base[s], 4) for s in range(3)]
    )
    assert np.allclose(per_seed_point, want_point, rtol=1e-9, atol=1e-12)


@check
def seeded_bootstrap_shared_resample_across_seeds():
    # arm and base preds identical across seeds -> the seed-mean bootstrap must equal the
    # single-seed bootstrap exactly; a per-seed independent resample would break this.
    rng = np.random.default_rng(15)
    _, y, cams = _toy_split(rng, n_cams=8, per_cam=40, n_classes=4)
    pa = rng.integers(0, 4, size=len(y))
    pb = y.copy()
    flip = rng.random(len(y)) < 0.4
    pb[flip] = (pb[flip] + 1) % 4
    one = fe.camera_bootstrap_delta_seeded(cams, y, pb[None, :], pa[None, :], 4, B=500, seed=17)
    three = fe.camera_bootstrap_delta_seeded(
        cams, y, np.tile(pb, (3, 1)), np.tile(pa, (3, 1)), 4, B=500, seed=17
    )
    for key in ("delta", "lb_one_sided", "ub_one_sided", "frac_positive"):
        assert abs(one[key] - three[key]) < 1e-12, key
    assert three["n_seeds"] == 3 and three["per_seed_delta"] == [one["delta"]] * 3


@check
def decision_readouts_follow_section_8():
    seeds = [1.2, 1.5, 1.8]
    out = fe.superiority_readout(1.5, 0.4, 2.6, seeds, 0.8, [0.3, 0.9, -0.1], 1.0)
    assert out["verdict"] == "PASS" and out["dev_pass"] and out["cal_confirm"]
    out = fe.superiority_readout(0.2, -0.1, 0.7, [0.1, 0.2, 0.3], 0.1, [0.0, 0.1, 0.2], 1.0)
    assert out["verdict"] == "FAIL"  # ub 0.7 < theta_eff 1.0: an effect that size is excluded
    out = fe.superiority_readout(1.5, -0.1, 3.0, seeds, 0.8, [0.3, 0.9, 0.2], 1.0)
    assert out["verdict"] == "INCONCLUSIVE" and out["escalation_indicated"]
    out = fe.superiority_readout(1.5, 0.4, 2.6, seeds, 0.3, [0.3, 0.9, 0.2], 1.0)
    assert out["verdict"] == "INCONCLUSIVE"  # V-cal does not confirm (0.3 < theta_eff/2)
    out = fe.superiority_readout(1.5, 0.4, 2.6, [1.2, -0.1, 1.8], 0.8, [0.3, 0.9, 0.2], 1.0)
    assert out["verdict"] == "INCONCLUSIVE"  # a seed delta is not positive
    assert fe.noninferiority_readout(-0.4, 0.2, 0.5)["verdict"] == "PASS"
    assert fe.noninferiority_readout(-0.9, -0.6, 0.5)["verdict"] == "FAIL"
    assert fe.noninferiority_readout(-0.7, -0.3, 0.5)["verdict"] == "INCONCLUSIVE"


def run_all() -> int:
    """Run every registered check; log per-check status. Returns the number of failures."""
    from loguru import logger

    failures = 0
    for fn in CHECKS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a failed check must not stop the others
            failures += 1
            logger.error(f"FAIL {fn.__name__}: {exc!r}")
        else:
            logger.info(f"ok   {fn.__name__}")
    logger.info(f"{len(CHECKS) - failures}/{len(CHECKS)} self-checks passed")
    return failures
