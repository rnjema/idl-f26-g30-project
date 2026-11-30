"""Crop-index staging CLI (WP0.5 continuation): cross-check detector boxes against labels and
stage the per-frame crop/full decisions that downstream classification consumes via
``--crop-aug`` in the cell trainer.

Crop is an **augmentation**, not a cell: the index only records, per train+val frame, whether a
training view may be cropped to the MegaDetector foreground. The cross-check rules (frozen in
the deviation log, 2026-11-30) are:

- ``animal label & box found``      -> ``crop``  (the agreement cell)
- ``animal label & no box``         -> ``full``  (MD miss; never crop away the animal)
- ``empty label & box found``       -> ``full``  (mostly low-conf FPs; never crop a false region)
- ``empty label & no box``          -> ``full``  (clean empty)
- ``motorcycle class``              -> ``full``  always: the label is not an animal, so an
  animal-category box on such a frame must not be cropped toward.

Labels are used at staging time only, on train+val; slab T is never in scope (the boxes cache
itself is train+val). The output is an interim artifact under the same T-discipline as
``boxes.parquet``.
"""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from iwild.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from iwild.data.build_boxes import read_parquet, sha256_file, write_parquet_atomic

app = typer.Typer(help=__doc__.split("\n\n")[0], no_args_is_help=True)

DEFAULT_BOXES = INTERIM_DATA_DIR / "loop" / "boxes.parquet"
DEFAULT_METADATA = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"
DEFAULT_NIGHT = INTERIM_DATA_DIR / "loop" / "night_flags.csv"
DEFAULT_OUT = INTERIM_DATA_DIR / "loop" / "crop_index.parquet"
LABELS_CSV = Path(__file__).resolve().parents[1] / "modeling" / "iwildcam_metadata" / "labels.csv"

SCHEMA_VERSION = "crop_index/v1"
RULES_VERSION = "crosscheck-v1"  # deviation log 2026-11-30: the five rules in the docstring
DEFAULT_PAD_FRAC = 0.1
EMPTY_Y = 0
MOTORCYCLE_Y = 172  # the only non-animal, non-empty class in the 182 (labels.csv)

INDEX_COLUMNS = [
    "filename",
    "split",
    "slab",
    "decision",
    "x1",
    "y1",
    "x2",
    "y2",
    "pad_frac",
    "agreement_cell",
    "night_dt",
]


def _load_labels(path: Path = LABELS_CSV) -> pd.DataFrame:
    labels = pd.read_csv(path)
    moto = labels.loc[labels["y"] == MOTORCYCLE_Y, "english"]
    assert (
        len(moto) == 1 and moto.iloc[0] == "motorcycle"
    ), f"labels.csv drifted: y={MOTORCYCLE_Y} is {moto.tolist()}, expected 'motorcycle'"
    return labels


def _padded(box: pd.Series, pad: float) -> tuple[float, float, float, float]:
    w, h = box["x2"] - box["x1"], box["y2"] - box["y1"]
    return (
        max(0.0, box["x1"] - pad * w),
        max(0.0, box["y1"] - pad * h),
        min(1.0, box["x2"] + pad * w),
        min(1.0, box["y2"] + pad * h),
    )


def _assert_valid(df: pd.DataFrame) -> None:
    assert list(df.columns) == INDEX_COLUMNS, f"columns {list(df.columns)} != {INDEX_COLUMNS}"
    assert df["filename"].is_unique, "duplicate filenames in crop index"
    assert set(df["split"].unique()) <= {
        "train",
        "val",
    }, f"T discipline: splits {sorted(df['split'].unique())} outside train+val"
    assert df["decision"].isin(["crop", "full"]).all()
    crop = df[df["decision"] == "crop"]
    coords = crop[["x1", "y1", "x2", "y2"]]
    assert coords.notna().all().all(), "crop row with null coordinates"
    assert ((coords >= 0.0) & (coords <= 1.0)).all().all(), "crop coords outside [0, 1]"
    assert (crop["x2"] > crop["x1"]).all() and (crop["y2"] > crop["y1"]).all(), "degenerate crop"
    assert crop["pad_frac"].notna().all(), "crop row without pad_frac"
    full = df[df["decision"] == "full"]
    assert full[["x1", "y1", "x2", "y2"]].isna().all().all(), "full row carrying coordinates"
    assert not df["agreement_cell"].isna().any(), "unclassified agreement cell"
    assert df["night_dt"].notna().all(), "night flags join incomplete"


@app.command()
def build_crop_index(
    boxes: Path = DEFAULT_BOXES,
    metadata: Path = DEFAULT_METADATA,
    night_flags: Path = DEFAULT_NIGHT,
    out: Path = DEFAULT_OUT,
    pad_frac: float = DEFAULT_PAD_FRAC,
) -> None:
    """Stage per-frame crop/full decisions from the boxes cache cross-checked with labels."""
    _load_labels()
    box_df = read_parquet(boxes)
    meta = pd.read_csv(metadata)
    night = pd.read_csv(night_flags)[["filename", "slab", "night_dt"]]

    assert set(box_df["split"].unique()) <= {
        "train",
        "val",
    }, f"T discipline: boxes cache carries splits {sorted(box_df['split'].unique())}"
    df = box_df.merge(meta[["filename", "y"]], on="filename", how="left", validate="1:1").merge(
        night, on="filename", how="left", validate="1:1"
    )
    assert df["y"].notna().all(), "boxes rows without a metadata label"
    assert df["night_dt"].notna().all(), "boxes rows without slab/night flags"

    df["label_empty"] = df["y"] == EMPTY_Y
    df["agreement_cell"] = "empty_clean"
    df.loc[df["label_empty"] & df["has_box"], "agreement_cell"] = "empty_fp"
    df.loc[~df["label_empty"] & df["has_box"], "agreement_cell"] = "animal_box"
    df.loc[~df["label_empty"] & df["is_empty"], "agreement_cell"] = "animal_miss"

    crop_mask = (~df["label_empty"]) & df["has_box"] & (df["y"] != MOTORCYCLE_Y)
    df["decision"] = "full"
    df.loc[crop_mask, "decision"] = "crop"
    df["pad_frac"] = pd.Series(pd.NA, index=df.index, dtype="Float32")
    df.loc[crop_mask, "pad_frac"] = pad_frac
    for col in ("x1", "y1", "x2", "y2"):
        df[col] = df[col].astype("Float32")

    padded = df.loc[crop_mask].apply(lambda r: _padded(r, pad_frac), axis=1)
    df.loc[crop_mask, ["x1", "y1", "x2", "y2"]] = pd.DataFrame(
        padded.tolist(), index=df.index[crop_mask], columns=["x1", "y1", "x2", "y2"]
    ).astype("Float32")
    df.loc[~crop_mask, ["x1", "y1", "x2", "y2"]] = pd.NA

    out_df = df[INDEX_COLUMNS].copy()
    _assert_valid(out_df)

    counts = out_df["agreement_cell"].value_counts().to_dict()
    n_moto = int((df["y"] == MOTORCYCLE_Y).sum())
    logger.info(f"agreement cells: {counts}")
    logger.info(
        f"decisions: crop={int(crop_mask.sum())} "
        f"({int(crop_mask.sum()) / len(out_df):.3f} of {len(out_df)}), "
        f"full={int((~crop_mask).sum())} (incl. {n_moto} motorcycle-class frames, all full)"
    )

    metadata_kv = {
        "schema_version": SCHEMA_VERSION,
        "rules_version": RULES_VERSION,
        "pad_frac": str(pad_frac),
        "boxes_sha256": sha256_file(boxes),
        "metadata_csv_sha256": sha256_file(metadata),
        "night_flags_sha256": sha256_file(night_flags),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_parquet_atomic(out_df, out, metadata_kv)
    logger.success(
        f"crop index -> {out} ({len(out_df)} rows, rules {RULES_VERSION}, p={pad_frac})"
    )


if __name__ == "__main__":
    app()
