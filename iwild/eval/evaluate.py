"""Typer CLI for the NCS eval bundle (Compendium Section 8; runbook "Analysis and decisions").

Commands:
- run:       one run's saved arrays (.npz) -> results.json + *_preds.npz (schema falsify_eval/v1,
             the teammate return contract). No GPU, no training.
- bootstrap: stats-lead aggregation: pair two arms' per-run bundles by seed, run the
             shared-resample camera-cluster bootstrap (B = 10,000, the SAME resample across arms
             and seeds), and emit the Section 8.2 decision readout (Delta_hat, one-sided 95%
             lower bound, theta_eff, PASS/FAIL/INCONCLUSIVE).
- self-test: the iwild.eval built-in checks (the scaffold promised unit tests but shipped none).

Run from the repo root: python -m iwild.eval.evaluate <command> ...
"""

import glob
import json
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from loguru import logger

from iwild.config import REPORTS_DIR
from iwild.eval import falsify_eval as fe

app = typer.Typer()

# Bundles are small JSON/npz receipts; they live under reports/, not the git-ignored data/ tree.
DEFAULT_OUT_DIR = REPORTS_DIR / "ascollab" / "eval_bundles"


@app.command()
def run(
    input_npz: Path = typer.Option(..., "--input-npz", help="run's saved arrays (see docstring)"),
    lane: str = typer.Option(..., "--lane", help="lane tag, e.g. L1"),
    cell: str = typer.Option(..., "--cell", help="cell tag, e.g. A+L+R"),
    seed: int = typer.Option(..., "--seed"),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, "--out-dir"),
    tau_frozen: Optional[float] = typer.Option(
        None,
        "--tau-frozen",
        help="freeze C at this tau (e.g. the cell-A choice) instead of " "cross-fitting on V-dev",
    ),
    n_classes: Optional[int] = typer.Option(
        None, "--n-classes", help="default: inferred from logits_vdev.shape[1]"
    ),
):
    """Evaluate one run from its saved arrays and write the results bundle.

    The input .npz must carry logits_vdev, y_vdev, cam_vdev, logits_vcal, y_vcal, cam_vcal and
    log_prior (log slab-A class frequencies, length n_classes); optionally feat_probe_fit,
    cam_probe_fit, feat_probe_eval, cam_probe_eval (slab-A camera-ID probe) and feat_vdev
    (RankMe). Writes <out_dir>/<lane>-<cell>-s<seed>_results.json + *_preds.npz.
    """
    if not input_npz.exists():
        logger.error(f"input npz not found: {input_npz}")
        raise typer.Exit(code=1)
    try:
        bundle = fe.run_from_npz(
            input_npz, lane, cell, seed, out_dir, tau_frozen=tau_frozen, n_classes=n_classes
        )
    except ValueError as exc:
        logger.error(f"{input_npz}: {exc}")
        raise typer.Exit(code=1) from exc
    logger.success(
        f"{bundle['run_id']}: tau={bundle['tau']} "
        f"v_dev F1={bundle['v_dev_macro_f1_after_C']:.4f} "
        f"v_cal F1={bundle['v_cal_macro_f1_after_C']:.4f} "
        f"probe={bundle['probe_acc']:.4f} (chance {bundle['probe_chance']:.4f}) "
        f"rankme={bundle['rankme']:.1f}"
    )
    logger.info(f"bundle written to {out_dir}/{bundle['run_id']}_results.json (+ preds npz)")


def _load_arm_bundles(pattern: str) -> dict:
    """Map seed -> (results dict, preds path) for every results.json matching the glob."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        logger.error(f"no results.json matched glob: {pattern}")
        raise typer.Exit(code=1)
    runs = {}
    for p in paths:
        res = json.loads(Path(p).read_text())
        if res.get("schema") != fe.RESULTS_SCHEMA:
            logger.error(f"{p}: schema {res.get('schema')!r}, expected {fe.RESULTS_SCHEMA!r}")
            raise typer.Exit(code=1)
        seed = int(res["seed"])
        if seed in runs:
            logger.error(f"{p}: duplicate seed {seed} for this arm")
            raise typer.Exit(code=1)
        preds = Path(p).parent / res["preds_npz"]
        if not preds.exists():
            logger.error(f"{p}: referenced preds npz missing: {preds}")
            raise typer.Exit(code=1)
        runs[seed] = (res, preds)
    return runs


def _check_arm_consistent(runs: dict, name: str) -> tuple:
    lanes = {r["lane"] for r, _ in runs.values()}
    cells = {r["cell"] for r, _ in runs.values()}
    n_classes = {int(r["n_classes"]) for r, _ in runs.values()}
    if len(lanes) != 1 or len(cells) != 1 or len(n_classes) != 1:
        logger.error(f"{name} arm mixes lanes/cells/class counts: {lanes} {cells} {n_classes}")
        raise typer.Exit(code=1)
    return lanes.pop(), cells.pop(), n_classes.pop()


def _stack_split(runs: dict, seeds: list, split: str) -> tuple:
    """Stack per-seed preds for one split, asserting every seed saw the same cam/y ordering."""
    cam0 = y0 = None
    preds = []
    for s in seeds:
        with np.load(runs[s][1]) as npz:
            cam, y, pred = npz[f"{split}_cam"], npz[f"{split}_y"], npz[f"{split}_pred"]
        if cam0 is None:
            cam0, y0 = cam, y
        elif not (np.array_equal(cam, cam0) and np.array_equal(y, y0)):
            logger.error(f"seed {s}: {split} cam/y ordering differs across seeds of one arm")
            raise typer.Exit(code=1)
        preds.append(pred)
    return cam0, y0, np.stack(preds)


@app.command()
def bootstrap(
    base: str = typer.Option(..., "--base", help="glob of the baseline arm's *_results.json"),
    arm: str = typer.Option(..., "--arm", help="glob of the candidate arm's *_results.json"),
    out: Optional[Path] = typer.Option(None, "--out", help="default: <out-dir>/aggregate-*.json"),
    B: int = typer.Option(10000, "--B"),
    seed: int = typer.Option(0, "--seed", help="bootstrap rng seed (share it across comparisons)"),
    alpha: float = typer.Option(0.05, "--alpha", help="0.025 for stage-2 primaries (Section 8.3)"),
    theta_declared: float = typer.Option(1.0, "--theta-declared", help="0.5 for the S2 claim"),
    cell_a: Optional[str] = typer.Option(
        None, "--cell-a", help="glob of cell-A *_results.json for the noise floor (Section 8.1)"
    ),
    mode: str = typer.Option("superiority", "--mode", help="superiority | noninferiority"),
    min_cal_positive: int = typer.Option(2, "--min-cal-positive"),
):
    """Aggregate two arms into the shared-resample camera bootstrap + Section 8.2 decision.

    Pairs the arms' per-run bundles by seed, asserts a shared eval set, resamples cameras
    (B draws, the same draw for every arm and seed) for V-dev (primary) and V-cal
    (confirmation), and writes one aggregate JSON with the decision readout.
    """
    base_runs, arm_runs = _load_arm_bundles(base), _load_arm_bundles(arm)
    if set(base_runs) != set(arm_runs):
        logger.error(
            f"seed sets differ: base {sorted(base_runs)} vs arm {sorted(arm_runs)} "
            "(arms are paired by seed)"
        )
        raise typer.Exit(code=1)
    seeds = sorted(base_runs)
    base_lane, base_cell, n_cls = _check_arm_consistent(base_runs, "base")
    arm_lane, arm_cell, n_cls_arm = _check_arm_consistent(arm_runs, "arm")
    if n_cls != n_cls_arm:
        logger.error(f"n_classes differ: base {n_cls} vs arm {n_cls_arm}")
        raise typer.Exit(code=1)
    boots = {}
    for split in ("vdev", "vcal"):
        cam_b, y_b, pred_b = _stack_split(base_runs, seeds, split)
        cam_a, y_a, pred_a = _stack_split(arm_runs, seeds, split)
        if not (np.array_equal(cam_b, cam_a) and np.array_equal(y_b, y_a)):
            logger.error(f"{split}: base and arm eval sets differ (cam/y must match)")
            raise typer.Exit(code=1)
        boots[split] = fe.camera_bootstrap_delta_seeded(
            cam_b, y_b, pred_b, pred_a, n_cls, B=B, seed=seed, alpha=alpha
        )
    if cell_a:
        a_runs = _load_arm_bundles(cell_a)
        scores = [r["v_dev_macro_f1_after_C"] for r, _ in a_runs.values()]
        theta = fe.theta_eff_from_aa(scores, theta_declared=theta_declared)
        logger.info(
            f"noise floor: s={theta['s']:.3f} (raw {theta['s_raw']:.3f}), "
            f"SE_AA={theta['se_aa']:.3f}, theta_eff={theta['theta_eff']:.3f}"
        )
    else:
        theta = {
            "theta_eff": theta_declared,
            "theta_declared": theta_declared,
            "source": "declared only; pass --cell-a to measure s and SE_AA (Gate G2)",
        }
        logger.warning("no --cell-a glob: using theta_declared; the noise floor is unmeasured")
    if mode == "superiority":
        decision = fe.superiority_readout(
            boots["vdev"]["delta"],
            boots["vdev"]["lb_one_sided"],
            boots["vdev"]["ub_one_sided"],
            boots["vdev"]["per_seed_delta"],
            boots["vcal"]["delta"],
            boots["vcal"]["per_seed_delta"],
            theta["theta_eff"],
            min_cal_positive=min_cal_positive,
        )
    elif mode == "noninferiority":
        theta_ni = max(0.5, 2.0 * theta["se_aa"]) if "se_aa" in theta else theta_declared
        decision = fe.noninferiority_readout(
            boots["vdev"]["lb_one_sided"], boots["vdev"]["ub_one_sided"], theta_ni
        )
    else:
        logger.error(f"unknown mode {mode!r} (superiority | noninferiority)")
        raise typer.Exit(code=1)
    summary = {
        "schema": fe.AGGREGATE_SCHEMA,
        "mode": mode,
        "base": {
            "lane": base_lane,
            "cell": base_cell,
            "seeds": seeds,
            "runs": [base_runs[s][0]["run_id"] for s in seeds],
        },
        "arm": {
            "lane": arm_lane,
            "cell": arm_cell,
            "seeds": seeds,
            "runs": [arm_runs[s][0]["run_id"] for s in seeds],
        },
        "theta": theta,
        "vdev": boots["vdev"],
        "vcal": boots["vcal"],
        "decision": decision,
    }
    out_path = out
    if out_path is None:
        tag = f"{base_cell}-vs-{arm_cell}".replace("+", "")
        out_path = DEFAULT_OUT_DIR / f"aggregate-{base_lane}-{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    dev = boots["vdev"]
    logger.success(
        f"{base_cell} -> {arm_cell}: Delta_hat_dev={dev['delta']:+.4f} "
        f"[{dev['lb_one_sided']:+.4f}, {dev['ub_one_sided']:+.4f}] one-sided {1 - alpha:.0%}, "
        f"seeds positive {dev['n_seeds_positive']}/{dev['n_seeds']} -> {decision['verdict']}"
    )
    logger.info(f"aggregate written to {out_path}")


@app.command("self-test")
def self_test():
    """Run the iwild.eval built-in checks (synthetic data, no GPU, no dataset)."""
    from iwild.eval import selftest

    failures = selftest.run_all()
    if failures:
        logger.error(f"{failures} self-check(s) failed")
        raise typer.Exit(code=1)
    logger.success("all iwild.eval self-checks passed")


if __name__ == "__main__":
    app()
