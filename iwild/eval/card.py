"""Card-level aggregation driver for the NCS falsification program (build ticket NCS-GAP-3).

Turns one preregistration JSON into the full card readout the stats lead pastes into the weekly
readout: prereg-chain verification (assertion A4 downstream), per-claim paired-by-seed
camera-cluster bootstrap readouts (Compendium Section 8.2), theta_eff from the card's A/A cell
(Section 8.1), the ladder, the master-falsifier (camera-ID probe) table, the efficiency columns
(Pillar 2), and the master decision-table row (Section 10).

CLI:
    python -m iwild.eval.card --prereg reports/ascollab/prereg/prereg_X2_L1.template.json \
        --runs-root <dir> [--tracking-sheet reports/ascollab/tracking_sheet.csv] \
        [--records-dir $IWILD_MODELS_DIR/loop] [--aa-glob "<glob>"] \
        [--alpha 0.05] [--resample-seed 0] [--B-override N] [--manifest-sha256 HEX] \
        [--locked-eval --config-hash SHA256_OF_PREREG_FILE] --out <dir>

Inputs:
  * the preregistration JSON (claims, arms, theta_declared, seeds, bootstrap constants);
  * per-run results bundles (`*_results.json` + `*_preds.npz`, schema falsify_eval/v1)
    discovered recursively under --runs-root;
  * per-run provenance, resolved from the first available of: fields embedded in the
    results.json, the sibling `run_record.json` (the A4 run record, found beside the bundle or
    under --records-dir), or the tracking-sheet row for (lane, cell, seed). Every available
    source must agree; a run with no provenance does not count.

Units: bundles store macro-F1 as a fraction in [0, 1] (falsify_eval.macro_f1); every threshold
in the preregistrations (theta_declared 1.0 / 0.5, s_floor 0.30, gate G2 <= 2.0) is in
macro-F1 *points* (the 0-100 scale the WILDS leaderboard reports). This driver converts all
scores and deltas x100 at ingestion and reports in points (recorded as "units" in the output).

Chain assertions (loud failure, no partial output; Compendium Section 9 A4 + gap spec 6.3):
  1. every discovered bundle parses, carries schema falsify_eval/v1, and its run_id matches
     {lane}-{cell}-s{seed} (and the filename); no duplicate run ids or (lane, cell, seed) keys;
  2. every run's prereg_id equals this card's id (prereg filename without .json/.template);
  3. every run's manifest_sha256 equals the prereg's frozen value (or the explicit
     --manifest-sha256 / tracking-sheet fallback when the prereg is not yet frozen - the
     fallback is recorded as a deviation);
  4. the required cells/seeds per the prereg are complete - missing runs are listed in full;
     conditional cells are all-or-nothing; out-of-card bundles are excluded with a warning;
  5. per-sample preds share one eval set: identical vdev/vcal camera and label arrays across
     every run of the card (seed pairing and the shared-resample bootstrap depend on it), and
     the V-dev camera count matches the prereg's bootstrap.over when it states one;
  6. A3 downstream: a bundle referencing a locked (T/test) split is refused unless
     --locked-eval and --config-hash == sha256 of the prereg file (X8 only);
  7. bootstrap constants (B, sided, level) come from the prereg; CLI overrides are written
     into the output JSON's deviations;
  8. theta_eff is computed only from the card's A/A cell bundles (the prereg's
     theta_eff_source or --aa-glob), via falsify_eval.theta_eff_from_aa - never from anything
     else.

Output: one aggregate JSON (schema falsify_eval/card-v1) + one markdown decision-table
fragment, written atomically into --out as card_<prereg_id>.json / .md.

Smoke fixtures and evidence: reports/ascollab/readiness/aggregation_driver.md.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from loguru import logger
from tqdm import tqdm

from iwild.config import MODELS_DIR, REPORTS_DIR
from iwild.eval import falsify_eval as fe

CARD_SCHEMA = "falsify_eval/card-v1"
F1_SCALE = 100.0  # bundles store macro-F1 in [0, 1]; program thresholds are F1 points
S_FLOOR_DEFAULT = 0.30
G2_THRESHOLD = 2.0
THETA_DECLARED_PRIMARY = 1.0  # X0 sizes the program's primary threshold (S1 declares 1.0)
X0_AA_SOURCE = "X0_AA_six_seeds"
X0_AA_SEEDS = [0, 1, 2, 3, 4, 5]
PRED_KEY_RE = re.compile(r"^(vdev|vcal)_(cam|y|pred)$")
LOCKED_KEY_RE = re.compile(r"^(t|test)(_|$)", re.IGNORECASE)
LADDER_CHAIN = [("000", "A", "+A")]  # Compendium 8.2 lane ladder; +C/+W are not bundle-computable

DEFAULT_SHEET = REPORTS_DIR / "ascollab" / "tracking_sheet.csv"
DEFAULT_RECORDS_DIR = MODELS_DIR / "loop"

app = typer.Typer()


class CardError(Exception):
    """A protocol assertion failed; the card readout must not be produced."""


@dataclass
class RunBundle:
    """One discovered per-run results bundle plus its resolved provenance."""

    results_path: Path
    preds_path: Path
    data: dict
    lane: str
    cell: str
    seed: int
    run_id: str
    n_classes: int
    provenance: dict = field(default_factory=dict)
    record_path: Optional[Path] = None
    _preds: Optional[dict] = None

    def preds(self) -> dict:
        if self._preds is None:
            with np.load(self.preds_path) as npz:
                self._preds = {k: npz[k] for k in npz.files}
        return self._preds


@dataclass
class PreregMeta:
    path: Path
    data: dict
    prereg_id: str
    prereg_sha256: str
    lane: str
    experiment: str
    manifest_sha256: Optional[str]
    manifest_source: str
    frozen: bool
    status: str


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _slug(cell: str) -> str:
    return cell.replace("+", "")


def _run_id(lane: str, cell: str, seed: int) -> str:
    return f"{lane}-{_slug(cell)}-s{seed}"


def _points(x: float) -> float:
    return float(x) * F1_SCALE


def _min_cal_positive(n_seeds: int) -> int:
    """The prereg's V-cal rule '>= 2/3 of seed deltas positive', as a count."""
    return max(2, math.ceil(2 * n_seeds / 3))


def load_prereg(path: Path, manifest_override: Optional[str]) -> PreregMeta:
    if not path.exists():
        raise CardError(f"preregistration not found: {path}")
    data = json.loads(path.read_text())
    prereg_id = path.name[: -len(".json")] if path.name.endswith(".json") else path.name
    if prereg_id.endswith(".template"):
        prereg_id = prereg_id[: -len(".template")]
    frozen_manifest = data.get("manifest_sha256") or None
    manifest, source = frozen_manifest, "prereg"
    if manifest is None and manifest_override:
        manifest, source = manifest_override, "--manifest-sha256"
    status = str(data.get("status", ""))
    frozen = bool(frozen_manifest) and bool(data.get("frozen_on"))
    if "TEMPLATE" in status.upper():
        logger.warning(f"{path.name} carries status {status!r}: verdicts are provisional")
    return PreregMeta(
        path=path,
        data=data,
        prereg_id=prereg_id,
        prereg_sha256=_sha256_file(path),
        lane=str(data.get("lane", "")),
        experiment=str(data.get("experiment", "")),
        manifest_sha256=manifest,
        manifest_source=source,
        frozen=frozen,
        status=status,
    )


def expected_cells(prereg: dict) -> tuple[dict, dict]:
    """Required {cell: [seeds]} and conditional {cell: [seeds]} for this card."""
    if "aa" in prereg and "cells" not in prereg:  # X0 shape: the A/A noise-floor card
        aa = prereg["aa"]
        return {str(aa["cell"]): [int(s) for s in aa["seeds"]]}, {}
    seeds_block = prereg.get("seeds", {})
    default = seeds_block.get("default")
    if default is None:
        default = list(range(int(seeds_block["default_n"])))
    default = [int(s) for s in default]
    primary = seeds_block.get("primary")
    if primary is None:
        primary = list(range(int(seeds_block.get("primary_n", len(default)))))
    primary = [int(s) for s in primary]
    if "default_n" in seeds_block and len(default) != int(seeds_block["default_n"]):
        raise CardError(f"prereg seeds.default_n={seeds_block['default_n']} != {len(default)}")
    if "primary_n" in seeds_block and len(primary) != int(seeds_block["primary_n"]):
        raise CardError(f"prereg seeds.primary_n={seeds_block['primary_n']} != {len(primary)}")
    primary_cells = set(prereg.get("primary_cells", []))
    required = {str(c): (primary if c in primary_cells else default) for c in prereg["cells"]}
    if prereg.get("theta_eff_source") == X0_AA_SOURCE:
        # the X0 A/A six seeds of cell A are part of this card's evidence base (the X2
        # baseline shares them), so they are required even when the card's own seed tier
        # for cell A is smaller
        required["A"] = sorted(set(required.get("A", [])) | set(X0_AA_SEEDS))
    conditional = {str(c): default for c in prereg.get("conditional_cells", [])}
    return required, conditional


def load_sheet(path: Path) -> dict:
    """(lane, cell, seed) -> list of tracking-sheet rows (DictReader dicts)."""
    rows = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if not (row.get("seed") or "").strip():
                continue
            key = (row["lane"].strip(), row["cell"].strip(), int(row["seed"]))
            rows.setdefault(key, []).append(row)
    return rows


def discover_bundles(runs_root: Path) -> tuple[list, list]:
    """Find every *_results.json under runs_root; return (bundles, violations)."""
    violations = []
    bundles = []
    paths = sorted(runs_root.rglob("*_results.json"))
    if not paths:
        raise CardError(f"no *_results.json bundles found under {runs_root}")
    seen_ids, seen_keys = {}, {}
    for p in paths:
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            violations.append(f"{p}: unreadable results.json ({exc})")
            continue
        if data.get("schema") != fe.RESULTS_SCHEMA:
            violations.append(
                f"{p}: schema {data.get('schema')!r}, expected {fe.RESULTS_SCHEMA!r}"
            )
            continue
        try:
            lane, cell, seed = str(data["lane"]), str(data["cell"]), int(data["seed"])
            run_id = str(data["run_id"])
            preds_path = p.parent / str(data["preds_npz"])
            n_classes = int(data["n_classes"])
        except (KeyError, TypeError, ValueError) as exc:
            violations.append(f"{p}: missing/invalid bundle field ({exc})")
            continue
        want_id = _run_id(lane, cell, seed)
        if run_id != want_id:
            violations.append(f"{p}: run_id {run_id!r} != expected {want_id!r}")
        if p.name != f"{run_id}_results.json":
            violations.append(f"{p}: filename does not match run_id {run_id!r}")
        if run_id in seen_ids:
            violations.append(f"duplicate run_id {run_id}: {seen_ids[run_id]} and {p}")
        if (lane, cell, seed) in seen_keys:
            violations.append(f"duplicate run for (lane, cell, seed)={lane, cell, seed}: {p}")
        seen_ids.setdefault(run_id, p)
        seen_keys.setdefault((lane, cell, seed), p)
        if not preds_path.exists():
            violations.append(f"{p}: referenced preds npz missing: {preds_path}")
            continue
        bundles.append(RunBundle(p, preds_path, data, lane, cell, seed, run_id, n_classes))
    return bundles, violations


def _record_index(records_dir: Path) -> dict:
    """Scan records_dir once for run_record.json files, keyed by (lane, cell, seed)."""
    index = {}
    for p in sorted(records_dir.rglob("run_record.json")):
        try:
            rec = json.loads(p.read_text())
            index[(str(rec["lane"]), str(rec["cell"]), int(rec["seed"]))] = p
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return index


def find_run_record(
    bundle: RunBundle, runs_root: Path, records_dir: Optional[Path], index
) -> None:
    """Locate the A4 run record: beside the bundle, in a parent up to runs_root, or in
    records_dir (direct trainer layout first, then the scanned index). Sets bundle.record_path."""
    candidates = [bundle.results_path.parent]
    for parent in bundle.results_path.parents:
        candidates.append(parent)
        if parent == runs_root:
            break
    for d in candidates:
        cand = d / "run_record.json"
        if cand.exists():
            bundle.record_path = cand
            return
    if records_dir is not None and records_dir.exists():
        direct = records_dir / bundle.lane / _slug(bundle.cell) / f"s{bundle.seed}"
        cand = direct / "run_record.json"
        if cand.exists():
            bundle.record_path = cand
            return
        hit = index.get((bundle.lane, bundle.cell, bundle.seed))
        if hit is not None:
            bundle.record_path = hit


def resolve_provenance(bundle: RunBundle, sheet_rows: list, prereg_id: str, manifest: str) -> list:
    """A4 chain for one run: every available provenance source must agree with the card."""
    violations = []
    sources = []
    if "prereg_id" in bundle.data or "manifest_sha256" in bundle.data:
        sources.append(
            (
                "bundle",
                bundle.data.get("prereg_id"),
                bundle.data.get("manifest_sha256"),
                bundle.data.get("git_sha"),
            )
        )
    if bundle.record_path is not None:
        try:
            rec = json.loads(bundle.record_path.read_text())
            sources.append(
                (
                    "run_record",
                    rec.get("prereg_id"),
                    rec.get("manifest_sha256"),
                    rec.get("git_sha"),
                )
            )
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            violations.append(
                f"{bundle.run_id}: unreadable run record {bundle.record_path} ({exc})"
            )
    for row in sheet_rows:
        sources.append(
            (
                "tracking_sheet",
                row.get("prereg_id") or None,
                row.get("manifest_sha256") or None,
                None,
            )
        )
    prereg_ids = {s[1] for s in sources if s[1]}
    manifests = {s[2] for s in sources if s[2]}
    git_shas = {s[3] for s in sources if s[3]}
    if not prereg_ids:
        violations.append(
            f"{bundle.run_id}: no provenance source carries prereg_id "
            "(bundle fields, run_record.json, tracking sheet all empty)"
        )
    if not manifests:
        violations.append(f"{bundle.run_id}: no provenance source carries manifest_sha256")
    for pid in prereg_ids:
        if pid != prereg_id:
            violations.append(f"{bundle.run_id}: prereg_id {pid!r} != card {prereg_id!r}")
    for man in manifests:
        if man != manifest:
            violations.append(
                f"{bundle.run_id}: manifest_sha256 {man[:12]}... != prereg frozen "
                f"{manifest[:12]}..."
            )
    if len(prereg_ids) > 1:
        violations.append(
            f"{bundle.run_id}: provenance sources disagree on prereg_id {prereg_ids}"
        )
    if len(manifests) > 1:
        violations.append(
            f"{bundle.run_id}: provenance sources disagree on manifest_sha256 {manifests}"
        )
    if len(git_shas) > 1:
        logger.warning(f"{bundle.run_id}: provenance sources disagree on git_sha {git_shas}")
    bundle.provenance = {
        "prereg_id": next(iter(prereg_ids), None),
        "manifest_sha256": next(iter(manifests), None),
        "git_sha": next(iter(git_shas), None),
        "sources": [s[0] for s in sources],
        "run_record": str(bundle.record_path) if bundle.record_path else None,
    }
    return violations


def verify_chain(
    bundles: list,
    meta: PreregMeta,
    required: dict,
    conditional: dict,
    sheet: dict,
    runs_root: Path,
    records_dir: Optional[Path],
) -> tuple:
    """Filter to the card, check completeness and provenance. Returns
    (card_runs {(cell, seed): RunBundle}, violations, warnings, excluded)."""
    violations, warnings, excluded = [], [], []
    card_cells = set(required) | set(conditional)
    card_runs = {}
    index = None
    for b in tqdm(bundles, desc="verifying run provenance"):
        if b.lane != meta.lane:
            excluded.append(f"{b.run_id}: lane {b.lane} != card lane {meta.lane}")
            continue
        if b.cell not in card_cells:
            excluded.append(f"{b.run_id}: cell {b.cell} not in this card")
            continue
        expected = required.get(b.cell, conditional.get(b.cell))
        if b.seed not in expected:
            excluded.append(f"{b.run_id}: seed {b.seed} not in the prereg seed set {expected}")
            continue
        if records_dir is not None and index is None:
            index = _record_index(records_dir) if records_dir.exists() else {}
        find_run_record(b, runs_root, records_dir, index or {})
        rows = [
            r
            for r in sheet.get((b.lane, b.cell, b.seed), [])
            if (r.get("prereg_id") or "") == meta.prereg_id
        ]
        violations.extend(resolve_provenance(b, rows, meta.prereg_id, meta.manifest_sha256))
        if not rows:
            warnings.append(
                f"{b.run_id}: no tracking-sheet row for this prereg (sheet not updated?)"
            )
        card_runs[(b.cell, b.seed)] = b
    missing = [
        f"cell {cell} seed {seed} (expected {_run_id(meta.lane, cell, seed)})"
        for cell, seeds in required.items()
        for seed in seeds
        if (cell, seed) not in card_runs
    ]
    if missing:
        violations.append(
            f"missing {len(missing)} required run(s) - a run without its bundle does not count:\n"
            + "\n".join(f"  - {m}" for m in missing)
        )
    for cell, seeds in conditional.items():
        present = [s for s in seeds if (cell, s) in card_runs]
        if present and len(present) != len(seeds):
            violations.append(
                f"conditional cell {cell} is partially present (seeds {present} of {seeds}); "
                "conditional cells are all-or-nothing"
            )
    n_classes = {b.n_classes for b in card_runs.values()}
    if len(n_classes) > 1:
        violations.append(f"card runs disagree on n_classes: {sorted(n_classes)}")
    return card_runs, violations, warnings, excluded


def check_preds(
    card_runs: dict, meta: PreregMeta, locked_eval: bool, config_hash: Optional[str]
) -> list:
    """A3 downstream + the shared-eval-set pairing assertion, on the preds npz arrays."""
    violations = []
    unlock = locked_eval and config_hash == meta.prereg_sha256
    ref = {}
    for (cell, seed), b in sorted(card_runs.items()):
        keys = set(b.preds())
        unknown = [k for k in keys if not PRED_KEY_RE.match(k)]
        locked = [k for k in unknown if LOCKED_KEY_RE.match(k)]
        if locked and not unlock:
            violations.append(
                f"{b.run_id}: preds reference locked split keys {locked} - refused (A3 "
                "downstream; pass --locked-eval --config-hash <sha256 of the frozen prereg> "
                "for the X8 aggregation only)"
            )
        elif unknown:
            logger.warning(f"{b.run_id}: ignoring unknown preds keys {unknown}")
        for split in ("vdev", "vcal"):
            cam_key, y_key = f"{split}_cam", f"{split}_y"
            if cam_key not in keys or y_key not in keys:
                violations.append(f"{b.run_id}: preds missing {cam_key}/{y_key}")
                continue
            cam, y = b.preds()[cam_key], b.preds()[y_key]
            if split not in ref:
                ref[split] = (cam, y, b.run_id)
            elif not (np.array_equal(cam, ref[split][0]) and np.array_equal(y, ref[split][1])):
                violations.append(
                    f"{b.run_id}: {split} camera/label arrays differ from {ref[split][2]} - "
                    "the card must share one eval set (seed pairing + shared resamples)"
                )
    return violations


def compute_theta(meta: PreregMeta, card_runs: dict, aa_glob: Optional[str]) -> dict:
    """theta_eff from the card's A/A cell only (Compendium 8.1); never recomputed elsewhere."""
    prereg = meta.data
    aa_cell, aa_seeds, source = None, None, None
    if "aa" in prereg and "cells" not in prereg:
        aa_cell = str(prereg["aa"]["cell"])
        aa_seeds = [int(s) for s in prereg["aa"]["seeds"]]
        source = "prereg aa block (X0)"
        s_floor = float(prereg["aa"].get("s_floor", S_FLOOR_DEFAULT))
    else:
        s_floor = S_FLOOR_DEFAULT
        src = prereg.get("theta_eff_source")
        if src == X0_AA_SOURCE:
            aa_cell, aa_seeds, source = "A", list(X0_AA_SEEDS), X0_AA_SOURCE
        elif src is None:
            raise CardError("prereg has no theta_eff_source and no aa block")
        else:
            raise CardError(
                f"unrecognized theta_eff_source {src!r}; theta_eff may only come from the X0 "
                f"cell-A A/A bundles ({X0_AA_SOURCE!r}) or an explicit --aa-glob"
            )
    if aa_glob:
        import glob as globmod

        paths = sorted(globmod.glob(aa_glob))
        if not paths:
            raise CardError(f"--aa-glob matched nothing: {aa_glob}")
        aa_bundles = []
        for p in paths:
            data = json.loads(Path(p).read_text())
            if data.get("schema") != fe.RESULTS_SCHEMA:
                raise CardError(
                    f"{p}: schema {data.get('schema')!r}, expected {fe.RESULTS_SCHEMA!r}"
                )
            if str(data["lane"]) != meta.lane or str(data["cell"]) != aa_cell:
                raise CardError(
                    f"{p}: expected {meta.lane}/{aa_cell} A/A bundle, got "
                    f"{data['lane']}/{data['cell']}"
                )
            aa_bundles.append(
                RunBundle(
                    Path(p),
                    Path(p).parent / str(data["preds_npz"]),
                    data,
                    str(data["lane"]),
                    str(data["cell"]),
                    int(data["seed"]),
                    str(data["run_id"]),
                    int(data["n_classes"]),
                )
            )
        source = f"--aa-glob ({len(aa_bundles)} bundles)"
        run_ids = [b.run_id for b in aa_bundles]
        scores = [b.data["v_dev_macro_f1_after_C"] for b in aa_bundles]
    else:
        missing = [(aa_cell, s) for s in aa_seeds if (aa_cell, s) not in card_runs]
        if missing:
            raise CardError(
                f"theta_eff source {source}: missing A/A bundles {missing} - the noise floor "
                "must come from the card's own cell-A runs"
            )
        run_ids = [card_runs[(aa_cell, s)].run_id for s in aa_seeds]
        scores = [card_runs[(aa_cell, s)].data["v_dev_macro_f1_after_C"] for s in aa_seeds]
    theta = fe.theta_eff_from_aa(
        [_points(v) for v in scores], theta_declared=THETA_DECLARED_PRIMARY, s_floor=s_floor
    )
    theta["source"] = source
    theta["source_runs"] = run_ids
    theta["aa_cell"] = aa_cell
    theta["units"] = "macro-F1 points (bundle fractions x 100)"
    logger.info(
        f"noise floor ({source}): s={theta['s']:.3f} (raw {theta['s_raw']:.3f}), "
        f"SE_AA={theta['se_aa']:.3f} points over {len(run_ids)} A/A runs"
    )
    return theta


def _scaled_boot(boot: dict) -> dict:
    out = dict(boot)
    for key in ("delta", "lb_one_sided", "ub_one_sided"):
        out[key] = _points(out[key])
    out["per_seed_delta"] = [_points(d) for d in out["per_seed_delta"]]
    return out


def _boot(
    card_runs: dict,
    base_cell: str,
    arm_cell: str,
    split: str,
    seeds: list,
    n_classes: int,
    B: int,
    resample_seed: int,
    alpha: float,
) -> dict:
    """Shared-resample camera bootstrap of arm - base on one split, in F1 points."""
    cam0 = y0 = None
    preds_base, preds_arm = [], []
    for s in seeds:
        pb = card_runs[(base_cell, s)].preds()
        pa = card_runs[(arm_cell, s)].preds()
        cam_b, y_b = pb[f"{split}_cam"], pb[f"{split}_y"]
        if not (
            np.array_equal(cam_b, pa[f"{split}_cam"]) and np.array_equal(y_b, pa[f"{split}_y"])
        ):
            raise CardError(f"seed {s}: base/arm eval sets differ on {split}")
        if cam0 is None:
            cam0, y0 = cam_b, y_b
        elif not (np.array_equal(cam_b, cam0) and np.array_equal(y_b, y0)):
            raise CardError(f"seed {s}: eval set differs across seeds on {split}")
        preds_base.append(pb[f"{split}_pred"])
        preds_arm.append(pa[f"{split}_pred"])
    boot = fe.camera_bootstrap_delta_seeded(
        cam0,
        y0,
        np.stack(preds_base),
        np.stack(preds_arm),
        n_classes,
        B=B,
        seed=resample_seed,
        alpha=alpha,
    )
    return _scaled_boot(boot)


def comparison_readout(
    comp: dict,
    card_runs: dict,
    theta: dict,
    prereg: dict,
    eff_by_cell: dict,
    B: int,
    resample_seed: int,
    alpha: float,
) -> dict:
    """One prereg primary comparison: paired-by-seed shared-resample bootstrap + 8.2 verdict."""
    arm_cell, base_cell = str(comp["arms"][0]), str(comp["arms"][1])
    base_seeds = {s for c, s in card_runs if c == base_cell}
    arm_seeds = {s for c, s in card_runs if c == arm_cell}
    seeds = sorted(base_seeds & arm_seeds)
    if not seeds:
        raise CardError(f"{comp['id']}: no shared seeds between {base_cell} and {arm_cell}")
    if base_seeds != arm_seeds:
        logger.warning(
            f"{comp['id']}: seed sets differ ({sorted(base_seeds)} vs {sorted(arm_seeds)}); "
            f"pairing on the intersection {seeds}"
        )
    n_classes = card_runs[(base_cell, seeds[0])].n_classes
    vdev = _boot(card_runs, base_cell, arm_cell, "vdev", seeds, n_classes, B, resample_seed, alpha)
    vcal = _boot(card_runs, base_cell, arm_cell, "vcal", seeds, n_classes, B, resample_seed, alpha)
    theta_eff = max(float(comp["theta_declared"]), 2.0 * theta["se_aa"])
    ctype = str(comp["type"])
    if ctype == "superiority":
        confirm = prereg.get("confirm", {})
        min_pos = _min_cal_positive(len(seeds))
        decision = fe.superiority_readout(
            vdev["delta"],
            vdev["lb_one_sided"],
            vdev["ub_one_sided"],
            vdev["per_seed_delta"],
            vcal["delta"],
            vcal["per_seed_delta"],
            theta_eff,
            min_cal_positive=min_pos,
        )
        decision["confirm_rule"] = confirm.get("rule")
    elif ctype in ("non_inferiority", "noninferiority"):
        ctype = "non_inferiority"
        decision = fe.noninferiority_readout(vdev["lb_one_sided"], vdev["ub_one_sided"], theta_eff)
        decision["theta_ni"] = theta_eff
    else:
        raise CardError(f"{comp['id']}: unknown comparison type {comp['type']!r}")
    eff_base, eff_arm = eff_by_cell.get(base_cell, {}), eff_by_cell.get(arm_cell, {})
    efficiency = {
        "base": eff_base,
        "arm": eff_arm,
        "params_ratio": _ratio(
            eff_arm.get("params_total_mean"), eff_base.get("params_total_mean")
        ),
        "gmacs_ratio": _ratio(eff_arm.get("gmacs_mean"), eff_base.get("gmacs_mean")),
        "f1_per_gpu_hour_ratio": _ratio(
            eff_arm.get("f1_per_gpu_hour"), eff_base.get("f1_per_gpu_hour")
        ),
    }
    out = {
        "id": str(comp["id"]),
        "type": ctype,
        "arms": [arm_cell, base_cell],
        "delta_definition": f"({arm_cell}) - ({base_cell})",
        "seeds": seeds,
        "theta_declared": float(comp["theta_declared"]),
        "theta_eff": theta_eff,
        "delta_dev": vdev["delta"],
        "lb_one_sided": vdev["lb_one_sided"],
        "ub_one_sided": vdev["ub_one_sided"],
        "frac_positive": vdev["frac_positive"],
        "per_seed_delta": vdev["per_seed_delta"],
        "n_seeds_positive": vdev["n_seeds_positive"],
        "all_seeds_positive": vdev["n_seeds_positive"] == len(seeds),
        "vcal": {
            "delta_cal": vcal["delta"],
            "lb_one_sided": vcal["lb_one_sided"],
            "ub_one_sided": vcal["ub_one_sided"],
            "per_seed_delta": vcal["per_seed_delta"],
            "seeds_positive": f"{vcal['n_seeds_positive']}/{len(seeds)}",
            "min_seeds_positive": _min_cal_positive(len(seeds)),
            # the 8.2 V-cal confirmation rule exists for superiority only; for
            # non-inferiority the V-cal numbers are reported descriptively
            "confirmed": (bool(decision["cal_confirm"]) if ctype == "superiority" else None),
        },
        "verdict": decision["verdict"],
        "escalate_once": bool(decision.get("escalation_indicated", False)),
        "runs": {
            "base": [card_runs[(base_cell, s)].run_id for s in seeds],
            "arm": [card_runs[(arm_cell, s)].run_id for s in seeds],
        },
        "efficiency": efficiency,
        "bootstrap": {k: vdev[k] for k in ("B", "alpha", "seed", "n_cameras", "n_samples")},
        "decision": decision,
    }
    logger.info(
        f"{comp['id']} ({arm_cell} - {base_cell}): delta_dev={vdev['delta']:+.3f} "
        f"[{vdev['lb_one_sided']:+.3f}, {vdev['ub_one_sided']:+.3f}] vs theta {theta_eff:.3f} "
        f"-> {decision['verdict']}"
    )
    return out


def _ratio(a, b):
    if a is None or b in (None, 0):
        return None
    return a / b


def ladder_block(card_runs: dict, B: int, resample_seed: int, alpha: float) -> dict:
    """Compendium 8.2 lane ladder: per-cell levels + the bundle-computable increments."""
    cells = sorted({c for c, _ in card_runs})
    rungs = []
    for cell in cells:
        seeds = sorted(s for c, s in card_runs if c == cell)
        per_seed = [_points(card_runs[(cell, s)].data["v_dev_macro_f1_after_C"]) for s in seeds]
        rungs.append(
            {
                "cell": cell,
                "n_seeds": len(seeds),
                "v_dev_f1_mean": float(np.mean(per_seed)),
                "per_seed": per_seed,
            }
        )
    increments = []
    for base, arm, name in LADDER_CHAIN:
        if base in cells and arm in cells:
            seeds = sorted(
                {s for c, s in card_runs if c == base} & {s for c, s in card_runs if c == arm}
            )
            n_classes = card_runs[(base, seeds[0])].n_classes
            boot = _boot(card_runs, base, arm, "vdev", seeds, n_classes, B, resample_seed, alpha)
            increments.append(
                {"increment": name, "base_cell": base, "arm_cell": arm, "seeds": seeds, **boot}
            )
    return {
        "rungs": rungs,
        "increments": increments,
        "not_computable": [
            "+C: every bundle score is already after cross-fitted C; before-C scores are "
            "not in the falsify_eval/v1 contract",
            "+W: weight averaging is produced at promotion (X8), not per run",
        ],
    }


def master_falsifier_block(card_runs: dict, baseline_cell: str = "A") -> dict:
    """Per-cell camera-ID probe vs the baseline cell; descriptive (Compendium 8.5)."""
    cells = sorted({c for c, _ in card_runs})
    base_seeds = sorted(s for c, s in card_runs if c == baseline_cell)
    base_acc = {s: float(card_runs[(baseline_cell, s)].data["probe_acc"]) for s in base_seeds}
    base_mean = float(np.mean(list(base_acc.values()))) if base_acc else float("nan")
    base_rankme = [float(card_runs[(baseline_cell, s)].data["rankme"]) for s in base_seeds]
    base_rankme_mean = float(np.mean(base_rankme)) if base_rankme else float("nan")
    rows = []
    for cell in cells:
        seeds = sorted(s for c, s in card_runs if c == cell)
        accs = [float(card_runs[(cell, s)].data["probe_acc"]) for s in seeds]
        chances = [float(card_runs[(cell, s)].data["probe_chance"]) for s in seeds]
        rankmes = [float(card_runs[(cell, s)].data["rankme"]) for s in seeds]
        mean_acc = float(np.mean(accs))
        if cell == baseline_cell:
            delta, direction, seeds_fell = 0.0, "baseline", None
        else:
            delta = mean_acc - base_mean
            direction = "falls" if delta < 0 else ("rises" if delta > 0 else "flat")
            paired = [s for s in seeds if s in base_acc]
            seeds_fell = int(sum(accs[seeds.index(s)] < base_acc[s] for s in paired))
        rankme_mean = float(np.mean(rankmes))
        rows.append(
            {
                "cell": cell,
                "n_seeds": len(seeds),
                "probe_acc_mean": mean_acc,
                "probe_chance_mean": float(np.mean(chances)),
                "acc_minus_chance": mean_acc - float(np.mean(chances)),
                "per_seed_probe_acc": accs,
                "delta_vs_baseline": delta,
                "direction": direction,
                "seeds_fell": seeds_fell,
                "rankme_mean": rankme_mean,
                "rankme_drop_flag": bool(
                    np.isfinite(base_rankme_mean)
                    and cell != baseline_cell
                    and rankme_mean < 0.7 * base_rankme_mean
                ),
            }
        )
    return {"baseline_cell": baseline_cell, "descriptive_only": True, "rows": rows}


def efficiency_block(card_runs: dict) -> tuple:
    """Pillar-2 columns per cell from the A4 run records; missing records are noted, not fatal."""
    per_cell, by_cell_summary = [], {}
    for cell in sorted({c for c, _ in card_runs}):
        seeds = sorted(s for c, s in card_runs if c == cell)
        rows, missing = [], []
        for s in seeds:
            b = card_runs[(cell, s)]
            rec = None
            if b.record_path is not None:
                try:
                    rec = json.loads(b.record_path.read_text())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    rec = None
            f1 = _points(b.data["v_dev_macro_f1_after_C"])
            if rec is None:
                missing.append(s)
                rows.append(
                    {"seed": s, "run_id": b.run_id, "run_record": "missing", "v_dev_f1": f1}
                )
                continue
            hours = rec.get("train_gpu_hours")
            rows.append(
                {
                    "seed": s,
                    "run_id": b.run_id,
                    "params_total": rec.get("params_total"),
                    "params_trainable": rec.get("params_trainable"),
                    "gmacs_per_image": rec.get("gmacs_per_image"),
                    "train_gpu_hours": hours,
                    "search_gpu_hours": rec.get("search_gpu_hours"),
                    "peak_vram_gb": rec.get("peak_vram_gb"),
                    "mean_iterates": rec.get("mean_iterates"),
                    "v_dev_f1": f1,
                    "f1_per_gpu_hour": (f1 / hours) if hours else None,
                }
            )
        ok = [r for r in rows if "params_total" in r]
        summary = {
            "cell": cell,
            "n_seeds": len(seeds),
            "missing_records": missing,
            "params_total_mean": _mean_of(ok, "params_total"),
            "params_trainable_mean": _mean_of(ok, "params_trainable"),
            "gmacs_mean": _mean_of(ok, "gmacs_per_image"),
            "train_gpu_hours_total": _sum_of(ok, "train_gpu_hours"),
            "search_gpu_hours_total": _sum_of(ok, "search_gpu_hours"),
            "peak_vram_gb_max": _max_of(ok, "peak_vram_gb"),
            "mean_iterates": _mean_of(ok, "mean_iterates"),
            "v_dev_f1_mean": _mean_of(rows, "v_dev_f1"),
            "f1_per_gpu_hour": _mean_of(ok, "f1_per_gpu_hour"),
        }
        per_cell.append({"summary": summary, "runs": rows})
        by_cell_summary[cell] = summary
    return per_cell, by_cell_summary


def _mean_of(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _sum_of(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.sum(vals)) if vals else None


def _max_of(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.max(vals)) if vals else None


def mechanism_block(prereg: dict, card_runs: dict) -> dict:
    """Pre-registered mechanism checks (Compendium 8.5): descriptive only, never gating."""
    mech = prereg.get("mechanism")
    if not mech:
        return {"status": "no mechanism block in this prereg"}
    out = {
        "reading": mech.get("reading"),
        "M1": "not computable from results bundles (needs per-sample IR/day slice labels)",
        "M3": "not computable from results bundles (needs T=8 inference runs)",
    }
    need = ("A+L", "A+L+R", "A+L+R+PL")
    have = {c: sorted(s for cc, s in card_runs if cc == c) for c in need}
    common = (
        sorted(set.intersection(*[set(v) for v in have.values()])) if all(have.values()) else []
    )
    if common:
        r_gain = [
            _points(card_runs[("A+L+R", s)].data["v_dev_macro_f1_after_C"])
            - _points(card_runs[("A+L", s)].data["v_dev_macro_f1_after_C"])
            for s in common
        ]
        pl_gain = [
            _points(card_runs[("A+L+R+PL", s)].data["v_dev_macro_f1_after_C"])
            - _points(card_runs[("A+L", s)].data["v_dev_macro_f1_after_C"])
            for s in common
        ]
        mean_r, mean_pl = float(np.mean(r_gain)), float(np.mean(pl_gain))
        frac = (mean_pl / mean_r) if mean_r else None
        out["M2_placebo"] = {
            "seeds": common,
            "r_gain": mean_r,
            "placebo_gain": mean_pl,
            "recovered_frac": frac,
            "threshold": mech.get("M2_placebo_frac"),
            "consistent_with_R": (frac < mech["M2_placebo_frac"]) if frac is not None else None,
        }
    else:
        out["M2_placebo"] = (
            "not computable: needs cells A+L, A+L+R and A+L+R+PL on shared seeds "
            f"(present: {sorted(c for c in need if have[c])})"
        )
    return out


def gates_block(meta: PreregMeta, theta: dict, comparisons: list) -> dict:
    prereg = meta.data
    if "aa" in prereg and "cells" not in prereg:
        theta_eff = theta["theta_eff"]
        return {
            "G0": "external: harness assertions A1-A10 green (not computable from bundles)",
            "G2": {
                "theta_eff": theta_eff,
                "threshold": G2_THRESHOLD,
                "pass": bool(theta_eff <= G2_THRESHOLD),
                "on_fail": prereg.get("on_G2_fail"),
                "on_fail_again": prereg.get("on_G2_fail_again"),
            },
        }
    s1 = next((c for c in comparisons if c["type"] == "superiority"), None)
    return {
        "G7": {
            "rule": "loop-specific claims proceed only if S1 passed and V-cal confirmed",
            "pass": bool(s1 and s1["verdict"] == "PASS"),
            "s1_verdict": s1["verdict"] if s1 else None,
            "v_cal_confirmed": s1["vcal"]["confirmed"] if s1 else None,
        }
    }


def decision_row(meta: PreregMeta, comparisons: list, falsifier: dict, gates: dict) -> dict:
    """The Compendium Section 10 master decision-table row: OOD result x probe -> verdict."""
    if not comparisons:  # X0: the card is the G2 gate itself
        g2 = gates["G2"]
        if g2["pass"]:
            label = (
                "G2 PASS: theta_eff <= 2.0 - the recipe effect is resolvable on the 16 V-dev "
                "cameras; proceed to the X2 factorial"
            )
        else:
            label = f"G2 FAIL: theta_eff > 2.0 - {g2['on_fail']}"
        return {
            "label": label,
            "inputs": {"theta_eff": g2["theta_eff"], "threshold": G2_THRESHOLD},
        }
    s1 = next((c for c in comparisons if c["type"] == "superiority"), None)
    s2 = next((c for c in comparisons if c["type"] == "non_inferiority"), None)
    winner = s1["arms"][0] if s1 else None
    probe = next((r for r in falsifier["rows"] if r["cell"] == winner), None)
    probe_dir = probe["direction"] if probe else "unknown"
    inputs = {
        "S1": s1["verdict"] if s1 else None,
        "S2": s2["verdict"] if s2 else None,
        "winner_cell": winner,
        "probe_direction_winner": probe_dir,
        "probe_delta_winner": probe["delta_vs_baseline"] if probe else None,
        "escalate_once": s1["escalate_once"] if s1 else False,
    }
    if s1 and s1["verdict"] == "PASS" and probe_dir == "falls":
        label = (
            "NCS confirmed (stage-1 scope): S1 PASS and the camera-ID probe falls on the "
            "winning arm -> proceed to Phase 2 (suppression arms)"
        )
    elif s1 and s1["verdict"] == "PASS":
        label = (
            "NCS refuted (kill 1): S1 PASS but the camera-ID probe does not fall -> stop and "
            "diagnose; the recipe works for an unknown reason"
        )
    elif s1 and s1["verdict"] == "FAIL" and s2 and s2["verdict"] == "PASS":
        label = (
            "Efficiency result: S2 PASS without S1 -> the loop matches untied depth cheaper; "
            "no OOD claim"
        )
    elif s1 and s1["verdict"] == "FAIL" and s2 and s2["verdict"] == "FAIL":
        label = (
            "NCS refuted (kill 2): the capacity arm U+R+A is superior -> pivot the story to "
            "capacity, not invariance"
        )
    elif s1 and s1["verdict"] == "FAIL":
        label = (
            "Below resolution or null: S1 excluded and S2 unresolved -> honest null; report "
            "the intervals"
        )
    else:
        label = (
            f"Unresolved: S1 inconclusive (escalate_once={inputs['escalate_once']}) -> follow "
            "the prereg escalation before any verdict"
        )
    return {"label": label, "inputs": inputs}


def conditional_block(prereg: dict, card_runs: dict, conditional: dict, comparisons: list) -> dict:
    rule = prereg.get("conditional_rule")
    s1 = next((c for c in comparisons if c["id"] == "S1"), None)
    indicated = None
    if s1 is not None and rule:
        indicated = bool(
            s1["verdict"] == "PASS"
            or (s1["verdict"] == "INCONCLUSIVE" and s1["delta_dev"] >= s1["theta_eff"] / 2)
        )
    out = {}
    for cell, seeds in conditional.items():
        present = all((cell, s) in card_runs for s in seeds)
        out[cell] = {
            "present": present,
            "seeds": seeds,
            "indicated_by_rule": indicated,
            "rule": rule,
        }
    return out


def _fmt(x, nd=3, signed=True):
    if x is None:
        return "n/a"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def render_md(card: dict) -> str:
    """The weekly-readout fragment: claims, falsifier, ladder, efficiency, decision row."""
    meta_line = (
        f"- generated: {card['generated_on']} - schema `{card['schema']}` - units: "
        f"{card['units']}"
    )
    lines = [
        f"# Card readout - {card['card']['experiment']} / {card['card']['lane']} "
        f"(`{card['card']['prereg_id']}`)",
        "",
        meta_line,
        f"- prereg: `{card['card']['prereg_path']}` (sha256 `{card['card']['prereg_sha256'][:12]}"
        f"...`, frozen: {card['card']['prereg_frozen']}) - manifest "
        f"`{card['manifest_sha256'][:12]}...` - git `{card.get('git_sha') or 'unknown'}`",
        f"- runs verified: {len(card['runs'])} - B={card['B']} - resample seed "
        f"{card['resample_seed']} - alpha {card['alpha']}",
    ]
    th = card["theta"]
    theta_str = ", ".join(f"{k}={v:.3f}" for k, v in card["theta_eff"].items())
    lines.append(
        f"- noise floor ({th['source']}): s={th['s']:.3f} (raw {th['s_raw']:.3f}), "
        f"SE_AA={th['se_aa']:.3f} -> theta_eff {theta_str}"
    )
    lines += ["", "## Claims (Compendium 8.2)", ""]
    if card["comparisons"]:
        lines += [
            "| id | type | delta (arms) | delta_dev | one-sided CI | theta | seeds + | V-cal "
            "delta (k/n) | verdict |",
            "|----|------|--------------|-----------|--------------|-------|---------|"
            "----------------|---------|",
        ]
        for c in card["comparisons"]:
            ci = f"[{c['lb_one_sided']:+.3f}, {c['ub_one_sided']:+.3f}]"
            vcal = f"{c['vcal']['delta_cal']:+.3f} ({c['vcal']['seeds_positive']})"
            lines.append(
                f"| {c['id']} | {c['type']} | {c['delta_definition']} | {c['delta_dev']:+.3f} "
                f"| {ci} | {c['theta_eff']:.3f} | {c['n_seeds_positive']}/{len(c['seeds'])} "
                f"| {vcal} | **{c['verdict']}** |"
            )
        for c in card["comparisons"]:
            if c["escalate_once"] and c["verdict"] != "PASS":
                lines.append(
                    f"\n- {c['id']}: escalation indicated (delta_dev >= theta_eff/2) - the "
                    "pre-registered single escalation to n=5 applies."
                )
    else:
        g2 = card["gates"]["G2"]
        lines.append(
            f"No primary comparisons on this card. Gate **G2**: theta_eff "
            f"{g2['theta_eff']:.3f} vs threshold {g2['threshold']} -> "
            f"**{'PASS' if g2['pass'] else 'FAIL'}**."
        )
    lines += ["", "## Master falsifier (camera-ID probe, descriptive)", ""]
    lines += [
        "| cell | seeds | probe acc | chance | acc-chance | delta vs baseline | direction | "
        "seeds fell | RankMe |",
        "|------|-------|-----------|--------|------------|-------------------|-----------|"
        "------------|--------|",
    ]
    for r in card["master_falsifier"]["rows"]:
        fell = "-" if r["seeds_fell"] is None else str(r["seeds_fell"])
        lines.append(
            f"| {r['cell']} | {r['n_seeds']} | {r['probe_acc_mean']:.3f} | "
            f"{r['probe_chance_mean']:.3f} | {r['acc_minus_chance']:+.3f} | "
            f"{_fmt(r['delta_vs_baseline'])} | {r['direction']} | {fell} | "
            f"{r['rankme_mean']:.1f} |"
        )
    lines += ["", "## Ladder (V-dev macro-F1 after C, points)", ""]
    lines += [
        "| cell | seeds | V-dev F1 (mean) | per-seed |",
        "|------|-------|-----------------|----------|",
    ]
    for r in card["ladder"]["rungs"]:
        per_seed = ", ".join(f"{v:.2f}" for v in r["per_seed"])
        lines.append(f"| {r['cell']} | {r['n_seeds']} | {r['v_dev_f1_mean']:.3f} | {per_seed} |")
    for inc in card["ladder"]["increments"]:
        lines.append(
            f"\n- increment {inc['increment']} ({inc['arm_cell']} - {inc['base_cell']}): "
            f"{inc['delta']:+.3f} [{inc['lb_one_sided']:+.3f}, {inc['ub_one_sided']:+.3f}] "
            f"(shared-resample camera bootstrap)"
        )
    for nc in card["ladder"]["not_computable"]:
        lines.append(f"- not computable from bundles: {nc}")
    lines += ["", "## Efficiency (Pillar 2, from run records)", ""]
    lines += [
        "| cell | params (M) | GMACs/img | train GPU-h | search GPU-h | peak VRAM (GB) | "
        "V-dev F1 | F1 per GPU-h |",
        "|------|------------|-----------|-------------|--------------|----------------|"
        "----------|--------------|",
    ]
    for entry in card["efficiency"]:
        s = entry["summary"]
        params = "n/a" if s["params_total_mean"] is None else f"{s['params_total_mean'] / 1e6:.1f}"
        lines.append(
            f"| {s['cell']} | {params} | {_fmt(s['gmacs_mean'], 2, signed=False)} | "
            f"{_fmt(s['train_gpu_hours_total'], 2, signed=False)} | "
            f"{_fmt(s['search_gpu_hours_total'], 2, signed=False)} | "
            f"{_fmt(s['peak_vram_gb_max'], 1, signed=False)} | "
            f"{_fmt(s['v_dev_f1_mean'], 2, signed=False)} | "
            f"{_fmt(s['f1_per_gpu_hour'], 2, signed=False)} |"
        )
        if s["missing_records"]:
            lines.append(
                f"| - | missing run records for seeds {s['missing_records']} | | | | | | |"
            )
    mech = card.get("mechanism", {})
    if mech and "status" not in mech:
        lines += ["", "## Mechanism checks (descriptive, pre-registered)", ""]
        m2 = mech.get("M2_placebo")
        if isinstance(m2, dict):
            lines.append(
                f"- M2 placebo: R gain {m2['r_gain']:+.3f}, placebo recovers "
                f"{m2['recovered_frac']:.2f} of it (threshold {m2['threshold']}) -> "
                f"{'consistent with R-specific restoration' if m2['consistent_with_R'] else 'placebo recovers the gain - R mechanism doubted'}"
            )
        else:
            lines.append(f"- M2 placebo: {m2}")
        lines.append(f"- M1: {mech['M1']}")
        lines.append(f"- M3: {mech['M3']}")
    if card.get("conditional_cells"):
        lines += ["", "## Conditional cells", ""]
        for cell, info in card["conditional_cells"].items():
            lines.append(
                f"- `{cell}`: present={info['present']}, indicated by the pre-registered "
                f"rule={info['indicated_by_rule']} ({info['rule']})"
            )
    lines += ["", "## Gates", ""]
    for gate, info in card["gates"].items():
        if isinstance(info, dict):
            detail = info.get("rule") or info.get("on_fail") or ""
            lines.append(f"- **{gate}**: {'PASS' if info.get('pass') else 'FAIL'} - {detail}")
        else:
            lines.append(f"- **{gate}**: {info}")
    lines += ["", "## Decision-table row (Compendium Section 10)", ""]
    lines.append(f"> **{card['decision_table_row']['label']}**")
    lines.append(f"> inputs: `{json.dumps(card['decision_table_row']['inputs'])}`")
    if card["warnings"] or card["deviations"]:
        lines += ["", "## Warnings and deviations", ""]
        lines += [f"- WARNING: {w}" for w in card["warnings"]]
        lines += [f"- DEVIATION: {d}" for d in card["deviations"]]
    lines.append("")
    return "\n".join(lines)


@app.command()
def card(
    prereg: Path = typer.Option(..., "--prereg", help="preregistration JSON for this card"),
    runs_root: Path = typer.Option(
        ...,
        "--runs-root",
        help="dir with per-run *_results.json + *_preds.npz (searched " "recursively)",
    ),
    out: Path = typer.Option(..., "--out", help="output dir for card_<prereg_id>.json/.md"),
    tracking_sheet: Optional[Path] = typer.Option(
        None, "--tracking-sheet", help="defaults to reports/ascollab/tracking_sheet.csv if present"
    ),
    records_dir: Optional[Path] = typer.Option(
        None, "--records-dir", help="run_record.json tree (default: $IWILD_MODELS_DIR/loop)"
    ),
    aa_glob: Optional[str] = typer.Option(
        None, "--aa-glob", help="explicit glob of cell-A *_results.json for the noise floor"
    ),
    alpha: Optional[float] = typer.Option(
        None,
        "--alpha",
        help="one-sided error level; default from the prereg (1 - level). "
        "0.025 for stage-2 primaries",
    ),
    resample_seed: int = typer.Option(
        0, "--resample-seed", help="bootstrap rng seed; shared by every comparison"
    ),
    b_override: Optional[int] = typer.Option(
        None, "--B-override", help="override the prereg's bootstrap B (recorded as a deviation)"
    ),
    manifest_sha256: Optional[str] = typer.Option(
        None, "--manifest-sha256", help="frozen manifest hash if the prereg is not frozen yet"
    ),
    locked_eval: bool = typer.Option(
        False, "--locked-eval", help="A3 gate: allow bundles that reference slab T (X8 only)"
    ),
    config_hash: Optional[str] = typer.Option(
        None,
        "--config-hash",
        help="sha256 of the frozen prereg file (required with " "--locked-eval)",
    ),
):
    """Aggregate one preregistration card into the falsify_eval/card-v1 decision readout."""
    deviations = []
    try:
        meta = load_prereg(prereg, manifest_sha256)
        prereg_data = meta.data
        sheet_path = tracking_sheet
        if sheet_path is None and DEFAULT_SHEET.exists():
            sheet_path = DEFAULT_SHEET
        sheet = {}
        if sheet_path is not None:
            if not sheet_path.exists():
                raise CardError(f"tracking sheet not found: {sheet_path}")
            sheet = load_sheet(sheet_path)
            logger.info(
                f"tracking sheet: {sheet_path} ({sum(len(v) for v in sheet.values())} rows)"
            )
        if meta.manifest_sha256 is None and sheet:
            sheet_manifests = {
                (r.get("manifest_sha256") or "").strip()
                for rows in sheet.values()
                for r in rows
                if (r.get("prereg_id") or "") == meta.prereg_id
            }
            sheet_manifests.discard("")
            if len(sheet_manifests) == 1:
                meta.manifest_sha256 = sheet_manifests.pop()
                meta.manifest_source = "tracking sheet"
        if meta.manifest_sha256 is None:
            raise CardError(
                "cannot verify the A4 chain: the prereg has no frozen manifest_sha256 and no "
                "--manifest-sha256 / tracking-sheet fallback was given. Freeze the prereg first "
                "(prereg README) or pass the frozen hash explicitly."
            )
        if meta.manifest_source != "prereg":
            deviations.append(
                f"manifest_sha256 taken from {meta.manifest_source} because the prereg is not "
                "frozen"
            )
        if not meta.frozen:
            deviations.append(
                "prereg not frozen (status/frozen_on/manifest incomplete) - verdicts are "
                "provisional"
            )
        boot = prereg_data.get("bootstrap", {})
        if boot and str(boot.get("sided", "one")).lower() != "one":
            raise CardError(
                f"prereg bootstrap.sided={boot.get('sided')!r}; only one-sided "
                "bounds are implemented (Compendium 8.2)"
            )
        B = int(boot.get("B", 10000))
        if b_override is not None:
            deviations.append(f"bootstrap B overridden to {b_override} (prereg: {B})")
            B = int(b_override)
        level = float(boot.get("level", 0.95))
        alpha_eff = float(alpha) if alpha is not None else round(1.0 - level, 10)
        if alpha is not None and abs(alpha_eff - (1.0 - level)) > 1e-12:
            deviations.append(f"alpha overridden to {alpha_eff} (prereg level {level})")
        logger.info(
            f"card {meta.experiment}/{meta.lane} ({meta.prereg_id}): B={B}, alpha={alpha_eff}, "
            f"resample seed {resample_seed}"
        )
        required, conditional = expected_cells(prereg_data)
        req_counts = {c: len(s) for c, s in required.items()}
        logger.info(f"required cells: {req_counts}; conditional: {list(conditional)}")
        bundles, violations = discover_bundles(runs_root)
        rec_dir = records_dir
        if rec_dir is None and DEFAULT_RECORDS_DIR.exists():
            rec_dir = DEFAULT_RECORDS_DIR
        card_runs, v2, warnings, excluded = verify_chain(
            bundles, meta, required, conditional, sheet, runs_root, rec_dir
        )
        violations.extend(v2)
        if not card_runs and not violations:
            violations.append(f"no bundles under {runs_root} belong to this card")
        if violations:
            for v in violations:
                logger.error(v)
            raise CardError(
                f"{len(violations)} chain assertion(s) failed; no card readout written"
            )
        for w in warnings:
            logger.warning(w)
        for e in excluded:
            logger.info(f"excluded: {e}")
        violations = check_preds(card_runs, meta, locked_eval, config_hash)
        over = str(boot.get("over", ""))
        m = re.search(r"(\d+)", over)
        if m and "vdev" in {k.split("_")[0] for b in card_runs.values() for k in b.preds()}:
            any_run = next(iter(card_runs.values()))
            n_cams = len(np.unique(any_run.preds()["vdev_cam"]))
            if n_cams != int(m.group(1)):
                violations.append(
                    f"V-dev has {n_cams} cameras but the prereg bootstrap.over says "
                    f"{m.group(1)} - slab drift or wrong runs root"
                )
        if violations:
            for v in violations:
                logger.error(v)
            raise CardError(f"{len(violations)} pairing/A3 assertion(s) failed")
        theta = compute_theta(meta, card_runs, aa_glob)
        eff_list, eff_by_cell = efficiency_block(card_runs)
        comparisons = [
            comparison_readout(
                comp, card_runs, theta, prereg_data, eff_by_cell, B, resample_seed, alpha_eff
            )
            for comp in prereg_data.get("primary_comparisons", [])
        ]
        theta_eff_map = {c["id"]: c["theta_eff"] for c in comparisons}
        if not comparisons:
            theta_eff_map = {"primary": theta["theta_eff"]}
        falsifier = master_falsifier_block(card_runs)
        gates = gates_block(meta, theta, comparisons)
        row = decision_row(meta, comparisons, falsifier, gates)
        git_shas = {b.provenance.get("git_sha") for b in card_runs.values()}
        git_shas.discard(None)
        runs_out = [
            {
                "run_id": b.run_id,
                "cell": b.cell,
                "seed": b.seed,
                "prereg_id": b.provenance.get("prereg_id"),
                "manifest_sha256": b.provenance.get("manifest_sha256"),
                "git_sha": b.provenance.get("git_sha"),
                "provenance_sources": b.provenance.get("sources"),
                "results_json": str(b.results_path),
                "preds_npz": str(b.preds_path),
                "v_dev_macro_f1_after_C": _points(b.data["v_dev_macro_f1_after_C"]),
                "v_cal_macro_f1_after_C": _points(b.data["v_cal_macro_f1_after_C"]),
                "probe_acc": b.data["probe_acc"],
                "probe_chance": b.data["probe_chance"],
                "rankme": b.data["rankme"],
            }
            for b in sorted(card_runs.values(), key=lambda b: (b.cell, b.seed))
        ]
        result = {
            "schema": CARD_SCHEMA,
            "units": "macro-F1 points (bundle fractions x 100)",
            "card": {
                "experiment": meta.experiment,
                "lane": meta.lane,
                "prereg_id": meta.prereg_id,
                "prereg_path": str(meta.path),
                "prereg_sha256": meta.prereg_sha256,
                "prereg_frozen": meta.frozen,
                "status": meta.status,
            },
            "manifest_sha256": meta.manifest_sha256,
            "manifest_source": meta.manifest_source,
            "git_sha": next(iter(git_shas), None),
            "generated_on": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "B": B,
            "resample_seed": resample_seed,
            "alpha": alpha_eff,
            "theta": theta,
            "theta_eff": theta_eff_map,
            "comparisons": comparisons,
            "ladder": ladder_block(card_runs, B, resample_seed, alpha_eff),
            "master_falsifier": falsifier,
            "efficiency": eff_list,
            "mechanism": mechanism_block(prereg_data, card_runs),
            "conditional_cells": conditional_block(
                prereg_data, card_runs, conditional, comparisons
            ),
            "gates": gates,
            "decision_table_row": row,
            "runs": runs_out,
            "excluded_bundles": excluded,
            "warnings": warnings,
            "deviations": deviations,
        }
    except CardError as exc:
        logger.error(f"card aggregation failed: {exc}")
        raise typer.Exit(code=1) from exc
    json_path = out / f"card_{meta.prereg_id}.json"
    md_path = out / f"card_{meta.prereg_id}.md"
    _atomic_write_text(json_path, json.dumps(result, indent=2) + "\n")
    _atomic_write_text(md_path, render_md(result))
    logger.success(
        f"card {meta.prereg_id}: {len(comparisons)} comparison(s), "
        f"verdicts {[c['verdict'] for c in comparisons] or ['G2 ' + ('PASS' if gates['G2']['pass'] else 'FAIL')]}"
    )
    logger.success(f"decision row: {row['label']}")
    logger.info(f"wrote {json_path} and {md_path}")


if __name__ == "__main__":
    app()
