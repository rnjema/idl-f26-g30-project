"""Coverage + integrity checker for ``boxes.parquet`` (NCS-GAP-1; gap_specs.md §4.2–4.3).

Asserts, loudly and with a non-zero exit on any violation:

- coverage: every ``metadata.csv`` filename in ``--splits`` has a boxes row (box or explicit
  empty-frame flag); fails below ``--require-coverage`` (default 1.0 — compendium §3 gate for the
  ``winner+crop`` arm);
- join integrity: every parquet filename exists in ``metadata.csv``, no duplicate keys;
- record validity: ``has_box`` XOR ``is_empty``; coordinates in [0, 1] with x2 > x1, y2 > y1 on
  boxed rows and null on empty rows; confidence in [0, 1]; category in {1, 2, 3}.

Also reports the box-count distribution and the empty-frame rate per slab (joining camera IDs
through ``slabs.json``), and writes the coverage report JSON the Data lead pastes into the shared
sheet (per-split counts, detector id/version/weights hash, threshold, metadata.csv sha256).

Example:
    python -m iwild.data.check_boxes --require-coverage 1.0 \
        --report $IWILD_REPORTS_DIR/ascollab/boxes_coverage.json
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from iwild.config import INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from iwild.data.build_boxes import (
    BOX_COLUMNS,
    COORD_COLUMNS,
    VALID_CATEGORIES,
    ParquetEngineError,
    read_parquet,
    read_parquet_metadata,
    sha256_file,
    write_json_atomic,
)

app = typer.Typer()

DEFAULT_BOXES = INTERIM_DATA_DIR / "loop" / "boxes.parquet"
DEFAULT_METADATA = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"
DEFAULT_SLABS = INTERIM_DATA_DIR / "loop" / "slabs.json"
DEFAULT_REPORT = REPORTS_DIR / "ascollab" / "boxes_coverage.json"
REPORT_SCHEMA = "boxes_coverage/v1"


def _check_records(df: pd.DataFrame, errors: list[str]) -> None:
    """Join-integrity and per-record validity rules (gap_specs.md §4.3)."""
    missing_cols = [c for c in BOX_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"parquet is missing columns {missing_cols} (not a boxes/v1 file?)")
        return
    n_dup = int(df["filename"].duplicated().sum())
    if n_dup:
        errors.append(f"{n_dup} duplicate filenames in parquet (one row per image required)")
    both = df["has_box"] == df["is_empty"]
    if bool(both.any()):
        errors.append(f"has_box XOR is_empty violated on {int(both.sum())} rows")
    boxed = df[df["has_box"].fillna(False)]
    if len(boxed):
        coords = boxed[COORD_COLUMNS]
        n_null = int(coords.isna().any(axis=1).sum())
        if n_null:
            errors.append(f"{n_null} boxed rows with null coordinates")
        bad_range = ~((coords >= 0.0) & (coords <= 1.0)).all(axis=1)
        if bool(bad_range.fillna(True).any()):
            errors.append(f"{int(bad_range.fillna(True).sum())} boxed rows outside [0, 1]")
        degenerate = (boxed["x2"] <= boxed["x1"]) | (boxed["y2"] <= boxed["y1"])
        if bool(degenerate.fillna(True).any()):
            errors.append(f"{int(degenerate.fillna(True).sum())} degenerate boxes (x2>x1, y2>y1)")
        bad_conf = boxed["confidence"].isna() | ~boxed["confidence"].between(0.0, 1.0)
        if bool(bad_conf.any()):
            errors.append(f"{int(bad_conf.sum())} boxed rows with confidence null/outside [0, 1]")
        bad_cat = boxed["category"].isna() | ~boxed["category"].isin(list(VALID_CATEGORIES))
        if bool(bad_cat.any()):
            errors.append(
                f"{int(bad_cat.sum())} boxed rows with category outside {VALID_CATEGORIES}"
            )
    empty = df[df["is_empty"].fillna(False)]
    if len(empty) and bool(empty[COORD_COLUMNS].notna().any(axis=1).any()):
        n = int(empty[COORD_COLUMNS].notna().any(axis=1).sum())
        errors.append(f"{n} empty-frame rows carrying coordinates (must be null)")
    if df["detector"].nunique() > 1:
        errors.append(
            f"mixed detector provenance in one parquet: {sorted(df['detector'].unique())} — "
            "rebuild or split the cache"
        )


def _coverage(
    scope: pd.DataFrame, df: pd.DataFrame, meta: pd.DataFrame, errors: list[str]
) -> dict:
    scope_files = set(scope["filename"])
    unknown = set(df["filename"]) - set(scope["filename"])
    # filenames outside the requested splits are legal (e.g. a later T pass); unknown ones are not
    meta_files = set(meta["filename"])
    stray = sorted(f for f in unknown if f not in meta_files)
    if stray:
        errors.append(
            f"{len(stray)} parquet filenames absent from metadata.csv (e.g. {stray[:3]})"
        )
    covered = len(scope_files & set(df["filename"]))
    return {"images": len(scope_files), "covered": covered}


def _box_count_distribution(df: pd.DataFrame) -> dict:
    counts = df["n_detections"].astype("int64")
    bins = {
        "0": int((counts == 0).sum()),
        "1": int((counts == 1).sum()),
        "2": int((counts == 2).sum()),
        "3-5": int(counts.between(3, 5).sum()),
        "6-10": int(counts.between(6, 10).sum()),
        ">10": int((counts > 10).sum()),
    }
    return {
        "rows": int(len(counts)),
        "mean": float(counts.mean()) if len(counts) else 0.0,
        "p50": float(counts.quantile(0.5)) if len(counts) else 0.0,
        "p90": float(counts.quantile(0.9)) if len(counts) else 0.0,
        "max": int(counts.max()) if len(counts) else 0,
        "bins": bins,
    }


def _per_slab(scope: pd.DataFrame, df: pd.DataFrame, slabs_path: Path) -> dict | None:
    if not slabs_path.exists():
        logger.warning(f"slabs.json not found at {slabs_path}; skipping the per-slab breakdown")
        return None
    if df["filename"].duplicated().any():
        logger.warning("duplicate filenames in parquet; skipping the per-slab breakdown")
        return None
    payload = json.loads(Path(slabs_path).read_text())
    cam_to_slab = {int(c): slab for slab, cams in payload["slabs"].items() for c in cams}
    merged = scope.merge(
        df[["filename", "has_box", "is_empty"]], on="filename", how="left", validate="1:1"
    )
    merged["slab"] = merged["location_remapped"].map(cam_to_slab).fillna("unassigned")
    out = {}
    for slab, group in merged.groupby("slab"):
        cached = group[group["has_box"].notna()]
        n_empty = int(cached["is_empty"].sum())
        out[str(slab)] = {
            "images": int(len(group)),
            "cached": int(len(cached)),
            "with_box": int(cached["has_box"].sum()),
            "empty": n_empty,
            "empty_rate": (n_empty / len(cached)) if len(cached) else None,
        }
    return out


@app.command()
def check_boxes(
    boxes: Path = DEFAULT_BOXES,
    metadata: Path = DEFAULT_METADATA,
    slabs: Path = DEFAULT_SLABS,
    splits: str = "train,val",
    require_coverage: float = 1.0,
    report: Path = DEFAULT_REPORT,
):
    """Assert boxes.parquet coverage/integrity against metadata.csv; write the coverage report."""
    split_list = [s.strip() for s in splits.split(",") if s.strip()]
    if not 0.0 < require_coverage <= 1.0:
        raise typer.BadParameter("--require-coverage must be in (0, 1]")
    for path, what in ((boxes, "boxes parquet"), (metadata, "metadata.csv")):
        if not path.exists():
            logger.error(f"{what} not found at {path}")
            raise typer.Exit(code=1)

    try:
        df = read_parquet(boxes)
        box_meta = read_parquet_metadata(boxes)
    except ParquetEngineError as exc:
        logger.error(str(exc))
        raise typer.Exit(code=1) from exc
    meta = pd.read_csv(metadata)
    scope = meta.loc[
        meta["split"].isin(split_list), ["filename", "split", "location_remapped"]
    ].copy()

    errors: list[str] = []
    _check_records(df, errors)
    cov = _coverage(scope, df, meta, errors)
    cov["coverage"] = cov["covered"] / cov["images"] if cov["images"] else 0.0
    cov["ok"] = cov["coverage"] + 1e-12 >= require_coverage
    if not cov["ok"]:
        missing = cov["images"] - cov["covered"]
        errors.append(
            f"coverage {cov['coverage']:.4f} < required {require_coverage} "
            f"({missing} of {cov['images']} in-scope images have no box/empty-frame row)"
        )

    per_split = {}
    for split in split_list:
        s_scope = scope[scope["split"] == split]
        s_rows = df[df["split"] == split]
        covered = len(set(s_scope["filename"]) & set(s_rows["filename"]))
        per_split[split] = {
            "images": int(len(s_scope)),
            "with_box": int(s_rows["has_box"].sum()),
            "empty": int(s_rows["is_empty"].sum()),
            "coverage": (covered / len(s_scope)) if len(s_scope) else 0.0,
        }
    per_slab = _per_slab(scope, df, slabs)
    distribution = _box_count_distribution(df)

    logger.info(f"rows={len(df)} scope={cov['images']} images coverage={cov['coverage']:.4f}")
    for split, s in per_split.items():
        logger.info(
            f"  split {split}: {s['images']} images, {s['with_box']} with box, "
            f"{s['empty']} empty-frame, coverage {s['coverage']:.4f}"
        )
    if per_slab:
        for slab, s in sorted(per_slab.items()):
            rate = f"{s['empty_rate']:.3f}" if s["empty_rate"] is not None else "n/a"
            logger.info(
                f"  slab {slab}: {s['images']} images, {s['cached']} cached, "
                f"{s['empty']} empty (rate {rate})"
            )
    logger.info(f"  n_detections: {distribution}")

    report_payload = {
        "schema": REPORT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "boxes_path": str(boxes),
        "boxes_sha256": sha256_file(boxes),
        "metadata_path": str(metadata),
        "metadata_csv_sha256": sha256_file(metadata),
        "slabs_path": str(slabs) if per_slab else None,
        "splits": split_list,
        "require_coverage": require_coverage,
        "boxes_schema_version": box_meta.get("schema_version"),
        "detector_id": box_meta.get("detector_id"),
        "detector_version": box_meta.get("detector_version"),
        "detector_label": box_meta.get("detector_label"),
        "weights_sha256": box_meta.get("weights_sha256"),
        "conf_threshold": box_meta.get("conf_threshold"),
        "non_scientific": box_meta.get("non_scientific") == "true",
        "n_rows": int(len(df)),
        "coverage": cov,
        "per_split": per_split,
        "per_slab": per_slab,
        "box_count_distribution": distribution,
        "coverage_ok": not errors,
        "errors": errors,
    }
    write_json_atomic(report_payload, report)
    logger.info(f"Coverage report written to {report}")

    if errors:
        for error in errors:
            logger.error(f"CHECK FAILED: {error}")
        raise typer.Exit(code=1)
    logger.success(
        f"check_boxes PASS: coverage {cov['coverage']:.4f} over {cov['images']} images "
        f"(required {require_coverage}); report at {report}"
    )


if __name__ == "__main__":
    app()
