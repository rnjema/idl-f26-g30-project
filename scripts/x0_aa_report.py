"""X0 A/A noise-floor report: the G2 gate from the six cell-A seed runs.

Reads the synced per-seed bundles under reports/ascollab/results/x0-l1-A-s*/
(results_bundle/L1-A-s*_results.json + run_record.json), computes s / SE_AA /
theta_eff per Compendium Section 8.1 (via iwild.eval.falsify_eval.theta_eff_from_aa),
writes the gate JSON, and fills the seed rows of the tracking sheet. Runners do not
self-grade: this only assembles the numbers the stats lead signs off.
"""

import csv
import json
import re
from pathlib import Path
from typing import Optional

import typer
from loguru import logger

from iwild.eval import falsify_eval as fe

app = typer.Typer()

DEFAULT_RESULTS_DIR = Path("reports/ascollab/results")
DEFAULT_SHEET = Path("reports/ascollab/tracking_sheet.csv")
G2_LIMIT = 2.0


def _load_seed(results_dir: Path, run_prefix: str, seed: int) -> Optional[dict]:
    run_dir = results_dir / f"{run_prefix}-s{seed}"
    bundle = run_dir / "results_bundle" / f"L1-A-s{seed}_results.json"
    record = run_dir / "run_record.json"
    if not bundle.exists():
        return None
    out = {"seed": seed, **json.loads(bundle.read_text())}
    if record.exists():
        rec = json.loads(record.read_text())
        out["train_gpu_hours"] = rec.get("train_gpu_hours")
        out["lr_multiplier"] = rec.get("lr_multiplier")
    return out


@app.command()
def main(
    results_dir: Path = typer.Option(DEFAULT_RESULTS_DIR, "--results-dir"),
    run_prefix: str = typer.Option(
        "x0-l1-A", "--run-prefix", help="run-id prefix; x0b-l1-A for the 6-epoch re-floor"
    ),
    sheet: Path = typer.Option(DEFAULT_SHEET, "--sheet"),
    out: Path = typer.Option(DEFAULT_RESULTS_DIR / "x0_aa_noise_floor.json", "--out"),
    theta_declared: float = typer.Option(1.0, "--theta-declared"),
    s_floor: float = typer.Option(0.30, "--s-floor"),
    allow_partial: bool = typer.Option(
        False, "--allow-partial", help="report on whatever seeds exist (dry runs only)"
    ),
):
    """Compute the X0 A/A noise floor and the G2 verdict; update the tracking sheet."""
    seeds = list(range(6))
    runs = {s: _load_seed(results_dir, run_prefix, s) for s in seeds}
    missing = [s for s, r in runs.items() if r is None]
    if missing and not allow_partial:
        logger.error(f"missing seed bundles: {missing} (sync first, or --allow-partial)")
        raise typer.Exit(code=1)
    have = [r for r in runs.values() if r is not None]
    if len(have) < 2:
        logger.error("need at least two seed bundles for a sample SD")
        raise typer.Exit(code=1)

    # Section 8.1 thresholds (theta_declared, s_floor, the 2.0 G2 limit) are in
    # macro-F1 percentage points; the bundles store fractions.
    scores = [r["v_dev_macro_f1_after_C"] * 100.0 for r in have]
    theta = fe.theta_eff_from_aa(scores, theta_declared=theta_declared, s_floor=s_floor)
    g2_pass = theta["theta_eff"] <= G2_LIMIT
    payload = {
        "experiment": "X0" if run_prefix == "x0-l1-A" else run_prefix.split("-")[0].upper(),
        "lane": "L1",
        "cell": "A",
        "units": "macro-F1 percentage points",
        **theta,
        "g2_limit": G2_LIMIT,
        "g2_pass": g2_pass,
        "per_seed": [
            {
                "seed": r["seed"],
                "v_dev_macro_f1_after_C": r["v_dev_macro_f1_after_C"],
                "v_cal_macro_f1_after_C": r.get("v_cal_macro_f1_after_C"),
                "probe_acc": r.get("probe_acc"),
                "train_gpu_hours": r.get("train_gpu_hours"),
                "lr_multiplier": r.get("lr_multiplier"),
            }
            for r in sorted(have, key=lambda r: r["seed"])
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    for r in payload["per_seed"]:
        logger.info(
            f"seed {r['seed']}: v_dev={r['v_dev_macro_f1_after_C']:.4f} "
            f"v_cal={r['v_cal_macro_f1_after_C']:.4f} probe={r['probe_acc']:.4f} "
            f"gpu_h={r['train_gpu_hours']}"
        )
    verdict = "PASS" if g2_pass else "FAIL"
    logger.info(
        f"noise floor: s={theta['s']:.4f} pts (raw {theta['s_raw']:.4f}, floor {s_floor}), "
        f"SE_AA={theta['se_aa']:.4f}, theta_eff={theta['theta_eff']:.4f} "
        f"(declared {theta_declared})"
    )
    (logger.success if g2_pass else logger.warning)(
        f"G2 {verdict}: theta_eff={theta['theta_eff']:.4f} vs limit {G2_LIMIT}"
        + ("" if g2_pass else " - prereg: escalate to n=5 or cut noise, repeat A/A")
    )

    if sheet.exists() and run_prefix == "x0-l1-A":
        rows = list(csv.reader(sheet.open()))
        hdr, data = rows[0], rows[1:]
        i_status, i_lr, i_f1, i_gpu = (
            hdr.index("status"),
            hdr.index("lr_mult"),
            hdr.index("v_dev_macroF1_afterC"),
            hdr.index("gpu_hours"),
        )
        by_seed = {r["seed"]: r for r in have}
        n_filled = 0
        for row in data:
            m = re.fullmatch(r"L1,A,(\d+)", f"{row[0]},{row[1]},{row[2]}")
            if not m or row[7]:  # seed rows only (lr trials carry lr_mult)
                continue
            seed = int(m.group(1))
            if seed in by_seed:
                r = by_seed[seed]
                row[i_status] = "done"
                row[i_f1] = f"{r['v_dev_macro_f1_after_C']:.4f}"
                if r.get("train_gpu_hours") is not None:
                    row[i_gpu] = f"{r['train_gpu_hours']:.2f}"
                if r.get("lr_multiplier") is not None:
                    row[i_lr] = str(r["lr_multiplier"])
                n_filled += 1
        with sheet.open("w", newline="") as f:
            csv.writer(f).writerows([hdr] + data)
        logger.info(f"tracking sheet: filled {n_filled} seed rows")
    logger.info(f"gate JSON written to {out}")


if __name__ == "__main__":
    app()
