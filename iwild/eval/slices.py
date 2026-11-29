"""X1 slice replication (gate G5) — label-free slices on cell-A predictions.

Implements the compendium's X1 card and the guidebook's fixed slice definitions
("label-free slices, fixed before any model run"):

- IR: per-image mean HSV saturation below the Otsu threshold of the slab-A
  saturation histogram (the threshold is recorded); day: otherwise.
- few-camera species: seen at <= 2 slab-A cameras; many-camera: >= 11.
- confident error: wrong prediction with softmax confidence >= 0.9.

Commands:
  saturation  per-image mean HSV saturation for the non-locked slabs, from a local
              images root or by streaming the S3 shard tars (slab-T members are
              never decoded — A3 keeps T unread).
  gate        the three G5 checks for one synced run directory (eval_input.npz +
              logits/b_gate.npz + results_bundle), written as a readout JSON.

Slice accuracy is reported for raw argmax and after-C predictions; the gate reads
the raw ones (the prior analysis had no C) on both splits (V_dev and B_gate).
"""

import io
import json
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import typer
from loguru import logger
from PIL import Image
from sklearn.metrics import f1_score

from iwild.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from iwild.eval import falsify_eval as fe

app = typer.Typer()

DEFAULT_METADATA = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"
DEFAULT_SLABS = INTERIM_DATA_DIR / "loop" / "slabs.json"
DEFAULT_SAT = INTERIM_DATA_DIR / "loop" / "saturation.npz"
UNLOCKED_SLABS = ("A", "B_memory", "B_gate", "V_dev", "V_cal")  # T stays unread (A3)
CAMERA_COL = "location_remapped"


def mean_hsv_channel_jpeg(img_bytes: bytes, channel: str) -> float:
    """Mean of one HSV channel ('S' saturation, 'V' luminance) of an encoded image, in [0, 1]."""
    with Image.open(io.BytesIO(img_bytes)) as im:
        ch = np.asarray(im.convert("HSV").getchannel(channel), dtype=np.float32)
    return float(ch.mean() / 255.0)


def mean_saturation_jpeg(img_bytes: bytes) -> float:
    """Mean HSV saturation of one encoded image, in [0, 1]."""
    return mean_hsv_channel_jpeg(img_bytes, "S")


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's between-class-variance threshold on [0, 1] (256 bins)."""
    hist, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    centers = (edges[:-1] + edges[1:]) / 2.0
    p = hist.astype(float)
    if p.sum() == 0:
        raise ValueError("empty histogram")
    p /= p.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    sigma_b2 = np.where(denom > 0, (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0.0)
    return float(centers[int(np.argmax(sigma_b2))])


def _iter_shard_members(shard_url: str) -> Iterator[tuple[str, bytes]]:
    """Stream one S3 tar shard, yielding (basename, bytes) per member."""
    proc = subprocess.Popen(
        ["aws", "s3", "cp", shard_url, "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    assert proc.stdout is not None
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        for member in tf:
            if member.isfile():
                fobj = tf.extractfile(member)
                if fobj is not None:
                    yield Path(member.name).name, fobj.read()
    if proc.wait() != 0:
        raise RuntimeError(f"aws s3 cp failed for {shard_url}")


def _chan_one(item: tuple[str, bytes, str]) -> tuple[str, float]:
    name, blob, channel = item
    try:
        return name, mean_hsv_channel_jpeg(blob, channel)
    except Exception as exc:  # corrupt member: record NaN, never silently drop
        logger.warning(f"undecodable image {name}: {exc}")
        return name, float("nan")


def _chan_one_path(item: tuple[str, str]) -> tuple[str, float]:
    path_str, channel = item
    p = Path(path_str)
    return _chan_one((p.name, p.read_bytes(), channel))


def _build_cache(
    channel: str,
    key: str,
    metadata: Path,
    slabs_path: Path,
    out: Path,
    images_root: Optional[Path],
    shards_prefix: str,
    workers: int,
    limit_shards: Optional[int],
) -> None:
    """Shared body of the saturation/luminance commands: one streaming pass, one npz."""
    meta = pd.read_csv(metadata)
    slabs = json.loads(slabs_path.read_text())["slabs"]
    cam2slab = {c: s for s, cs in slabs.items() for c in cs}
    keep = meta[meta[CAMERA_COL].map(cam2slab).isin(UNLOCKED_SLABS)]
    wanted = set(keep["filename"])
    logger.info(f"{len(wanted)} images in slabs {UNLOCKED_SLABS} (T excluded)")

    results: dict[str, float] = {}
    if images_root is not None:
        paths = [images_root / f for f in sorted(wanted)]
        missing = [p for p in paths if not p.exists()]
        assert not missing, f"{len(missing)} images missing under {images_root}"
        with ProcessPoolExecutor(max_workers=workers) as pool:
            args = ((str(p), channel) for p in paths)
            for i, (name, val) in enumerate(pool.map(_chan_one_path, args, chunksize=64)):
                results[name] = val
                if (i + 1) % 10000 == 0:
                    logger.info(f"{i + 1}/{len(paths)}")
    else:
        listing = subprocess.run(
            ["aws", "s3", "ls", shards_prefix], capture_output=True, text=True, check=True
        )
        shards = [
            shards_prefix + line.split()[-1]
            for line in listing.stdout.splitlines()
            if line.split()[-1].endswith(".tar")
        ]
        if limit_shards:
            shards = shards[:limit_shards]
        logger.info(f"streaming {len(shards)} shards from {shards_prefix}")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for si, shard in enumerate(shards):
                members = (
                    (name, blob, channel)
                    for name, blob in _iter_shard_members(shard)
                    if name in wanted
                )
                for name, val in pool.map(_chan_one, members, chunksize=64):
                    results[name] = val
                logger.info(f"shard {si + 1}/{len(shards)} done; {len(results)} so far")

    missing = wanted - set(results)
    n_nan = int(sum(1 for v in results.values() if np.isnan(v)))
    logger.info(f"computed {len(results)} {key} values; missing {len(missing)}; NaN {n_nan}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        filename=np.array(sorted(results), dtype=str),
        **{key: np.array([results[f] for f in sorted(results)], dtype=np.float32)},
    )
    logger.success(f"{key} cache written to {out}")


@app.command()
def saturation(
    metadata: Path = typer.Option(DEFAULT_METADATA, "--metadata"),
    slabs_path: Path = typer.Option(DEFAULT_SLABS, "--slabs"),
    out: Path = typer.Option(DEFAULT_SAT, "--out"),
    images_root: Optional[Path] = typer.Option(
        None, "--images-root", help="local flat images dir; omit to stream S3 shards"
    ),
    shards_prefix: str = typer.Option(
        "s3://iwild-g30-908768512508/data/shards/", "--shards-prefix"
    ),
    workers: int = typer.Option(8, "--workers"),
    limit_shards: Optional[int] = typer.Option(
        None, "--limit-shards", help="debug: first N shards"
    ),
):
    """Compute + cache per-image mean HSV saturation for every non-locked slab image."""
    _build_cache(
        "S",
        "saturation",
        metadata,
        slabs_path,
        out,
        images_root,
        shards_prefix,
        workers,
        limit_shards,
    )


@app.command()
def luminance(
    metadata: Path = typer.Option(DEFAULT_METADATA, "--metadata"),
    slabs_path: Path = typer.Option(DEFAULT_SLABS, "--slabs"),
    out: Path = typer.Option(INTERIM_DATA_DIR / "loop" / "luminance.npz", "--out"),
    images_root: Optional[Path] = typer.Option(
        None, "--images-root", help="local flat images dir; omit to stream S3 shards"
    ),
    shards_prefix: str = typer.Option(
        "s3://iwild-g30-908768512508/data/shards/", "--shards-prefix"
    ),
    workers: int = typer.Option(8, "--workers"),
    limit_shards: Optional[int] = typer.Option(
        None, "--limit-shards", help="debug: first N shards"
    ),
):
    """Per-image mean HSV value (luminance) — the G5-failed M1 fallback's tertile input."""
    _build_cache(
        "V",
        "luminance",
        metadata,
        slabs_path,
        out,
        images_root,
        shards_prefix,
        workers,
        limit_shards,
    )


def _conf_pred(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = logits.astype(np.float32)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    return p.argmax(axis=1), p.max(axis=1)


def _accuracy(y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    return float((y[mask] == pred[mask]).mean()) if mask.any() else float("nan")


def _group_f1(y: np.ndarray, pred: np.ndarray, group_classes: set) -> tuple[float, int]:
    """Mean one-vs-rest F1 over the group's classes that have support; (mean, n_classes)."""
    present = np.unique(y)
    classes = np.array(sorted(set(present) & group_classes))
    if classes.size == 0:
        return float("nan"), 0
    f1s = f1_score(y, pred, labels=classes, average=None, zero_division=0)
    return float(np.mean(f1s)), int(classes.size)


def _split_readout(
    name: str,
    y: np.ndarray,
    logits: np.ndarray,
    sat: np.ndarray,
    otsu: float,
    log_prior: np.ndarray,
    tau: float,
    few_classes: set,
    many_classes: set,
    conf_cut: float,
) -> dict:
    ir = sat < otsu
    out = {"split": name, "n": int(len(y)), "n_ir": int(ir.sum()), "n_day": int((~ir).sum())}
    for tag, lg in (("raw", logits), ("after_C", fe.adjust(logits, log_prior, tau))):
        pred, conf = _conf_pred(lg)
        err = pred != y
        few_mean, few_n = _group_f1(y, pred, few_classes)
        many_mean, many_n = _group_f1(y, pred, many_classes)
        out[tag] = {
            "acc_day": _accuracy(y, pred, ~ir),
            "acc_ir": _accuracy(y, pred, ir),
            "ir_day_gap_points": 100.0 * (_accuracy(y, pred, ~ir) - _accuracy(y, pred, ir)),
            "few_camera_f1": few_mean,
            "few_camera_n_classes": few_n,
            "many_camera_f1": many_mean,
            "many_camera_n_classes": many_n,
            "few_over_many": (
                (few_mean / many_mean) if many_mean and many_mean > 0 else float("nan")
            ),
            "error_share": float(err.mean()),
            "confident_error_share": (
                float((conf[err] >= conf_cut).mean()) if err.any() else float("nan")
            ),
        }
    return out


@app.command()
def gate(
    run_dir: Path = typer.Option(
        ..., "--run-dir", help="synced run (eval_input.npz, logits/, results_bundle/)"
    ),
    metadata: Path = typer.Option(DEFAULT_METADATA, "--metadata"),
    slabs_path: Path = typer.Option(DEFAULT_SLABS, "--slabs"),
    sat_path: Path = typer.Option(DEFAULT_SAT, "--saturation"),
    out: Optional[Path] = typer.Option(None, "--out"),
    few_camera_max: int = typer.Option(2, "--few-camera-max"),
    many_camera_min: int = typer.Option(11, "--many-camera-min"),
    gap_min_points: float = typer.Option(9.0, "--gap-min-points"),
    ratio_max: float = typer.Option(0.5, "--ratio-max"),
    conf_cut: float = typer.Option(0.9, "--conf-cut"),
    conf_share_min: float = typer.Option(0.30, "--conf-share-min"),
):
    """Run the three G5 checks for one synced cell-A run; write the readout JSON."""
    payload = json.loads(slabs_path.read_text())
    slabs = payload["slabs"]
    meta = pd.read_csv(metadata)
    sat_cache = np.load(sat_path)
    sat_map = dict(zip(sat_cache["filename"].tolist(), sat_cache["saturation"].tolist()))

    # V-dev frame reconstruction (deterministic filter order == trainer's row order)
    cam2slab = {c: s for s, cs in slabs.items() for c in cs}
    by_camera = meta[meta["split"].isin(["train", "val"])].copy()
    by_camera["slab"] = by_camera[CAMERA_COL].map(cam2slab)
    vdev_frame = by_camera[by_camera["slab"] == "V_dev"].reset_index(drop=True)

    ev = np.load(run_dir / "eval_input.npz")
    assert np.array_equal(
        vdev_frame["location_remapped"].to_numpy(), ev["cam_vdev"]
    ), "V-dev frame reconstruction does not match eval_input row order"
    tau = json.loads(next((run_dir / "results_bundle").glob("*_results.json")).read_text())["tau"]
    log_prior = ev["log_prior"].astype(np.float64)

    bg = np.load(run_dir / "logits" / "b_gate.npz")
    splits = {}
    for name, y, logits, files in (
        (
            "v_dev",
            ev["y_vdev"],
            ev["logits_vdev"].astype(np.float32),
            vdev_frame["filename"].to_numpy(),
        ),
        ("b_gate", bg["y"], bg["logits"].astype(np.float32), bg["filename"].tolist()),
    ):
        sat = np.array([sat_map.get(f, np.nan) for f in files], dtype=np.float32)
        n_missing = int(np.isnan(sat).sum())
        assert n_missing == 0, f"{name}: {n_missing} images missing from the saturation cache"
        splits[name] = (y, logits, sat)

    slab_a = by_camera[by_camera["slab"] == "A"]
    otsu = otsu_threshold(
        np.array([sat_map[f] for f in slab_a["filename"] if f in sat_map], dtype=np.float32)
    )
    logger.info(f"Otsu threshold on slab A saturations: {otsu:.4f}")

    cam_count = slab_a.groupby("y")[CAMERA_COL].nunique()
    few_classes = set(cam_count[cam_count <= few_camera_max].index)
    many_classes = set(cam_count[cam_count >= many_camera_min].index)
    logger.info(
        f"species groups: {len(few_classes)} few-camera (<={few_camera_max}), "
        f"{len(many_classes)} many-camera (>={many_camera_min})"
    )

    readouts = {
        name: _split_readout(
            name,
            y,
            logits,
            sat,
            otsu,
            log_prior,
            tau,
            few_classes,
            many_classes,
            conf_cut,
        )
        for name, (y, logits, sat) in splits.items()
    }
    checks = {}
    for name, r in readouts.items():
        raw = r["raw"]
        checks[name] = {
            "ir_gap_pass": bool(raw["ir_day_gap_points"] >= gap_min_points),
            "few_camera_pass": (
                "inconclusive"
                if raw["few_camera_n_classes"] == 0
                else bool(raw["few_over_many"] <= ratio_max)
            ),
            "confident_error_pass": bool(raw["confident_error_share"] >= conf_share_min),
        }
    g5_pass = all(c["ir_gap_pass"] and c["confident_error_pass"] for c in checks.values())
    result = {
        "experiment": "X1",
        "gate": "G5",
        "run_dir": str(run_dir),
        "otsu_saturation": otsu,
        "policy": {
            "predictions": "raw argmax (after-C reported as sensitivity)",
            "splits": "both V_dev and B_gate must pass checks 1 and 3",
            "few_camera_max_cameras": few_camera_max,
            "many_camera_min_cameras": many_camera_min,
            "gap_min_points": gap_min_points,
            "ratio_max": ratio_max,
            "conf_cut": conf_cut,
            "conf_share_min": conf_share_min,
        },
        "readouts": readouts,
        "checks": checks,
        "g5_pass": bool(g5_pass),
    }
    for name, r in readouts.items():
        raw = r["raw"]
        logger.info(
            f"{name}: IR gap {raw['ir_day_gap_points']:.1f} pts "
            f"(day {raw['acc_day']:.3f} vs IR {raw['acc_ir']:.3f}), "
            f"few/many F1 {raw['few_camera_f1']:.3f}/{raw['many_camera_f1']:.3f} "
            f"(n={raw['few_camera_n_classes']}/{raw['many_camera_n_classes']}), "
            f"confident errors {raw['confident_error_share']:.3f}"
        )
    (logger.success if g5_pass else logger.warning)(f"G5 {'PASS' if g5_pass else 'FAIL'}")
    out = out or (run_dir / "x1_g5_readout.json")
    out.write_text(json.dumps(result, indent=2))
    logger.info(f"readout written to {out}")


@app.command("self-test")
def self_test():
    """Synthetic checks: Otsu on a bimodal histogram; gate math on a toy split."""
    rng = np.random.default_rng(0)
    bimodal = np.concatenate([rng.normal(0.15, 0.03, 5000), rng.normal(0.65, 0.05, 5000)])
    thr = otsu_threshold(np.clip(bimodal, 0, 1))
    # between-class variance plateaus across the gap; any point inside it separates the modes
    assert 0.2 < thr < 0.6, thr

    n, n_cls = 400, 5
    y = rng.integers(0, n_cls, n)
    logits = rng.normal(size=(n, n_cls)).astype(np.float32)
    logits[np.arange(n), y] += 2.0  # mostly right
    sat = np.where(rng.random(n) < 0.5, 0.1, 0.8).astype(np.float32)
    # make IR half systematically wrong
    ir = sat < 0.5
    logits[ir] = rng.normal(size=(ir.sum(), n_cls)).astype(np.float32)
    out = _split_readout(
        "toy",
        y,
        logits,
        sat,
        0.5,
        np.zeros(n_cls),
        0.0,
        {0},
        {1, 2},
        0.9,
    )
    assert out["raw"]["ir_day_gap_points"] > 9.0, out["raw"]
    assert 0.0 <= out["raw"]["confident_error_share"] <= 1.0
    logger.success("slices self-test passed")


if __name__ == "__main__":
    app()
