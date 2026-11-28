"""Slab manifest for the looped-refinement protocol (ascollab compendium, Section 7).

Carves the official WILDS splits into camera-disjoint slabs:

    train (243 cameras) -> A 194 | B_memory 24 | B_gate 25
    val   (32 cameras)  -> V_dev 16 | V_cal 16
    test  (48 cameras)  -> T 48 (never read before the locked evaluation)

Commands:
- build:  write slabs.json (+ sha256) under data/interim/loop/ and run A1/A2 on it.
- verify: re-run assertions A1/A2 on the written manifest against metadata.csv.

Images with split id_val / id_test are not assigned to any slab (they share cameras with the
official train split and are not used by this protocol).

Assertions (protocol rules encoded in code, per AGENTS.md):
- A1: slabs are camera-disjoint, sizes as specified, every train/val/test image's camera
  belongs to exactly one slab.
- A2: no capture sequence crosses slabs. The check uses the first sequence column present
  ('sequence', 'sequence_remapped', or 'seq_id'); if none exists, A2 holds by
  camera-disjointness only and a warning is logged (runbook caveat).
"""

import hashlib
import json
import random
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from iwild.config import INTERIM_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

SEED = 30
CAMERA_COL = "location_remapped"
SEQUENCE_COLS = ("sequence", "sequence_remapped", "seq_id")
TRAIN_SLABS = (("A", 194), ("B_memory", 24), ("B_gate", 25))
VAL_SLABS = (("V_dev", 16), ("V_cal", 16))
EXPECTED_CAMERAS = {"train": 243, "val": 32, "test": 48}
DEFAULT_METADATA = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"
DEFAULT_OUT = INTERIM_DATA_DIR / "loop" / "slabs.json"


def _load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        logger.error(
            f"metadata.csv not found at {metadata_path}. Run `dataset.py download` first."
        )
        raise typer.Exit(code=1)
    return pd.read_csv(metadata_path)


def _cameras(metadata: pd.DataFrame, split: str) -> list[int]:
    cams = sorted(int(c) for c in metadata.loc[metadata["split"] == split, CAMERA_COL].unique())
    assert len(cams) == EXPECTED_CAMERAS[split], f"{split}: {len(cams)} cameras"
    return cams


def _carve(cameras: list[int], sizes: tuple, seed: int) -> dict[str, list[int]]:
    """Shuffle sorted camera IDs with a seeded RNG and cut consecutive blocks."""
    assert sum(n for _, n in sizes) == len(cameras)
    order = cameras[:]
    random.Random(seed).shuffle(order)
    out, start = {}, 0
    for name, n in sizes:
        stop = start + n
        out[name] = sorted(order[start:stop])
        start = stop
    return out


def carve_slabs(metadata: pd.DataFrame, seed: int = SEED) -> dict:
    slabs = _carve(_cameras(metadata, "train"), TRAIN_SLABS, seed)
    slabs.update(_carve(_cameras(metadata, "val"), VAL_SLABS, seed))
    slabs["T"] = _cameras(metadata, "test")
    payload = {"seed": seed, "camera_col": CAMERA_COL, "slabs": slabs}
    payload["sha256"] = manifest_hash(payload)
    return payload


def manifest_hash(payload: dict) -> str:
    canon = json.dumps(
        {"seed": payload["seed"], "slabs": payload["slabs"]}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canon.encode()).hexdigest()


def assert_protocol(metadata: pd.DataFrame, payload: dict) -> None:
    """A1: slabs camera-disjoint, sizes as specified. A2: no sequence crosses slabs."""
    slabs = payload["slabs"]
    assert payload["sha256"] == manifest_hash(payload), "manifest hash mismatch"
    names = list(slabs)
    for i, a in enumerate(names):
        nxt = i + 1
        rest = names[nxt:]
        for b in rest:
            assert not (set(slabs[a]) & set(slabs[b])), f"A1: cameras shared by {a} and {b}"
    for name, n in TRAIN_SLABS + VAL_SLABS:
        assert len(slabs[name]) == n, f"A1: slab {name} has {len(slabs[name])} cameras"
    assert len(slabs["T"]) == EXPECTED_CAMERAS["test"]

    cam_to_slab = {c: s for s, cams in slabs.items() for c in cams}
    assigned = metadata[metadata["split"].isin(["train", "val", "test"])].copy()
    assigned["slab"] = assigned[CAMERA_COL].map(cam_to_slab)
    assert assigned["slab"].notna().all(), "A1: image from an unassigned camera"
    seq_col = next((c for c in SEQUENCE_COLS if c in assigned.columns), None)
    if seq_col is not None:
        per_seq = assigned.groupby(seq_col)["slab"].nunique()
        assert (per_seq == 1).all(), f"A2: {(per_seq > 1).sum()} sequences cross slabs ({seq_col})"
        logger.info(f"A2 checked on sequence column {seq_col!r}: {len(per_seq)} sequences")
    else:
        logger.warning("metadata has no sequence column; A2 holds by camera-disjointness only")


@app.command()
def build(
    seed: int = SEED,
    metadata_path: Path = DEFAULT_METADATA,
    output_path: Path = DEFAULT_OUT,
):
    """Write the slab manifest and run A1/A2 on it."""
    metadata = _load_metadata(metadata_path)
    logger.info(f"Loaded {len(metadata)} rows from {metadata_path}")
    payload = carve_slabs(metadata, seed)
    assert_protocol(metadata, payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    sizes = {k: len(v) for k, v in payload["slabs"].items()}
    logger.success(f"Wrote {output_path} sha256={payload['sha256'][:12]} sizes={sizes}")


@app.command()
def verify(
    metadata_path: Path = DEFAULT_METADATA,
    manifest_path: Path = DEFAULT_OUT,
):
    """Re-check a written manifest against metadata.csv."""
    assert_protocol(_load_metadata(metadata_path), json.loads(manifest_path.read_text()))
    logger.success(f"{manifest_path} passes A1/A2")


if __name__ == "__main__":
    app()
