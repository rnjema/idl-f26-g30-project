"""Build exploratory data analysis (EDA) figures from the iWildCam v2.0 metadata.

Reads only metadata.csv (no images / no model runs) and produces report-ready
figures describing the dataset: split composition, class imbalance, per-camera
volume tails, and per-class support shift between train and unseen cameras.

Run after metadata.csv exists (see tmp/fetch_iwildcam_metadata.py or
`python iwild/dataset.py download`).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from iwild.config import RAW_DATA_DIR, REPORTS_DIR
from iwild.dataset import (
    EXPECTED_N_CLASSES,
    EXPECTED_SPLIT_SIZES,
    EXPECTED_TRAP_COUNTS,
    IWILDCAM_LABELS_PATH,
)

app = typer.Typer()

SPLIT_ORDER = ["train", "id_val", "id_test", "val", "test"]
SPLIT_LABELS = {
    "train": "Train",
    "id_val": "ID val",
    "id_test": "ID test",
    "val": "OOD val",
    "test": "OOD test",
}
SPLIT_COLOURS = {
    "train": "#1f78b4",
    "id_val": "#a6cee3",
    "id_test": "#a6cee3",
    "val": "#fdbf6f",
    "test": "#e66101",
}
# WILDS metadata encodes splits as ints if the csv was normalized by the wilds package
_SPLIT_INT_MAP = {0: "train", 1: "val", 2: "test", 3: "id_val", 4: "id_test"}


def _load_metadata(metadata_path: Path) -> pd.DataFrame:
    if not metadata_path.exists():
        raise typer.BadParameter(
            f"metadata.csv not found at {metadata_path}. Download the dataset first."
        )
    df = pd.read_csv(metadata_path)
    # Tolerate both raw WILDS column names and wilds-package-normalized ones
    if "split" not in df.columns:
        raise typer.BadParameter(f"metadata.csv at {metadata_path} has no 'split' column")
    if df["split"].dtype.kind in "iu":
        df["split"] = df["split"].map(_SPLIT_INT_MAP)
    if "y" not in df.columns and "category_id" in df.columns:
        df = df.rename(columns={"category_id": "y"})
    if "location_remapped" not in df.columns and "location" in df.columns:
        df = df.rename(columns={"location": "location_remapped"})
    missing = {"y", "location_remapped", "split"} - set(df.columns)
    if missing:
        raise typer.BadParameter(f"metadata.csv missing columns: {sorted(missing)}")
    return df


def _verify(df: pd.DataFrame) -> None:
    """Protocol assertions: split sizes, class count, trap counts, no cross-split traps."""
    counts = df["split"].value_counts().to_dict()
    for split, expected in EXPECTED_SPLIT_SIZES.items():
        assert (
            counts.get(split) == expected
        ), f"split {split}: got {counts.get(split)}, expected {expected}"
    assert df["y"].nunique() == EXPECTED_N_CLASSES, "unexpected class count"
    # The OOD slabs are defined by camera trap; ID val/test reuse train cameras
    traps = df.groupby("split")["location_remapped"].nunique().to_dict()
    assert traps.get("train") == EXPECTED_TRAP_COUNTS["train"]
    assert traps.get("val") == EXPECTED_TRAP_COUNTS["val"]
    assert traps.get("test") == EXPECTED_TRAP_COUNTS["test"]
    for split in ("id_val", "id_test"):
        assert traps.get(split) == EXPECTED_TRAP_COUNTS["train"], f"{split} must reuse train traps"
    train_traps = set(df.loc[df["split"] == "train", "location_remapped"])
    for split in ("val", "test"):
        overlap = train_traps & set(df.loc[df["split"] == split, "location_remapped"])
        assert not overlap, f"location leakage: {len(overlap)} traps in train and {split}"
    logger.success("Verified split sizes, 182 classes, trap counts, and no location leakage")


def _species_names() -> dict[int, str]:
    labels = pd.read_csv(IWILDCAM_LABELS_PATH)
    name_col = "name" if "name" in labels.columns else labels.columns[-1]
    y_col = "y" if "y" in labels.columns else labels.columns[0]
    return dict(zip(labels[y_col], labels[name_col].astype(str)))


@app.command()
def main(
    metadata_path: Path = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv",
    output_dir: Path = REPORTS_DIR / "midterm",
) -> None:
    """Regenerate dataset EDA figures and summary stats without touching images."""
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    df = _load_metadata(metadata_path)
    _verify(df)
    names = _species_names()

    split_counts = df["split"].value_counts()
    train = df[df["split"] == "train"]
    ood_test = df[df["split"] == "test"]
    class_counts = train["y"].value_counts()
    test_class_counts = ood_test["y"].value_counts()
    cam_counts = train["location_remapped"].value_counts()

    stats = {
        "n_images": int(len(df)),
        "n_classes": int(df["y"].nunique()),
        "split_images": {s: int(split_counts.get(s, 0)) for s in SPLIT_ORDER},
        "train_trap_count": int(cam_counts.size),
        "images_per_train_camera": {
            "min": int(cam_counts.min()),
            "median": float(cam_counts.median()),
            "max": int(cam_counts.max()),
            "gini": float(_gini(cam_counts.to_numpy())),
        },
        "empty_class": {
            "train_images": int((train["y"] == 0).sum()),
            "train_fraction": float((train["y"] == 0).mean()),
        },
        "rarest_classes_in_train": [
            {"y": int(y), "name": names.get(int(y), "?"), "train_images": int(n)}
            for y, n in class_counts.tail(10).items()
        ],
        "classes_unseen_in_ood_test": int(
            len(set(class_counts.index) - set(test_class_counts.index))
        ),
        "singleton_train_classes": int((class_counts == 1).sum()),
    }

    # --- Figure 1: split composition ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.8))
    axes[0].bar(
        [SPLIT_LABELS[s] for s in SPLIT_ORDER],
        [stats["split_images"][s] for s in SPLIT_ORDER],
        color=[SPLIT_COLOURS[s] for s in SPLIT_ORDER],
    )
    axes[0].set_ylabel("Images")
    axes[0].set_title("Images per split", fontsize=9)
    trap_counts = {
        "train": EXPECTED_TRAP_COUNTS["train"],
        "id_val": EXPECTED_TRAP_COUNTS["train"],
        "id_test": EXPECTED_TRAP_COUNTS["train"],
        "val": EXPECTED_TRAP_COUNTS["val"],
        "test": EXPECTED_TRAP_COUNTS["test"],
    }
    axes[1].bar(
        [SPLIT_LABELS[s] for s in SPLIT_ORDER],
        [trap_counts[s] for s in SPLIT_ORDER],
        color=[SPLIT_COLOURS[s] for s in SPLIT_ORDER],
    )
    axes[1].set_ylabel("Camera traps")
    axes[1].set_title("Camera traps per split (ID reuses train traps)", fontsize=9)
    for ax in axes:
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "eda_split_composition.pdf")
    plt.close(fig)

    # --- Figure 2: class imbalance ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.8))
    sorted_counts = class_counts.sort_values(ascending=False)
    axes[0].plot(range(len(sorted_counts)), sorted_counts.to_numpy(), color="#1f78b4")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Class rank (train, sorted by frequency)")
    axes[0].set_ylabel("Train images (log)")
    axes[0].set_title("Class frequency spectrum", fontsize=9)
    top = sorted_counts.head(12)
    short = lambda s: (s[:22] + "…") if len(s) > 23 else s  # noqa: E731
    axes[1].barh(
        [short(names.get(int(y), str(y))) for y in top.index][::-1],
        top.to_numpy()[::-1],
        color="#1f78b4",
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Train images (log)")
    axes[1].set_title("12 most frequent classes", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "eda_class_imbalance.pdf")
    plt.close(fig)

    # --- Figure 3: per-camera volume tail ------------------------------------
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    bins = _log_bins(cam_counts.min(), cam_counts.max())
    ax.hist(cam_counts, bins=bins, color="#1f78b4", edgecolor="white", lw=0.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Images per train camera (log)")
    ax.set_ylabel("Cameras (log)")
    ax.set_title(
        f"Train camera volumes: median {cam_counts.median():.0f}, max {cam_counts.max():.0f}",
        fontsize=9,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "eda_camera_volumes.pdf")
    plt.close(fig)

    # --- Figure 4: per-class support, train vs unseen cameras -----------------
    support = (
        pd.DataFrame({"train": class_counts})
        .join(pd.DataFrame({"ood_test": test_class_counts}), how="outer")
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(
        support["train"] + 0.5,
        support["ood_test"] + 0.5,
        s=8,
        alpha=0.5,
        color="#1f78b4",
        lw=0,
    )
    lim = max(support["train"].max(), support["ood_test"].max()) * 1.5
    ax.plot([0.5, lim], [0.5, lim], ls="--", color="#666666", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Train support (images, log)")
    ax.set_ylabel("OOD-test support (images, log)")
    ax.set_title("Per-class support: train vs unseen cameras", fontsize=9)
    n_unseen = int((support["ood_test"] == 0).sum())
    ax.annotate(
        f"{n_unseen} classes absent from OOD test",
        xy=(0.03, 0.95),
        xycoords="axes fraction",
        fontsize=8,
        va="top",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures / "eda_class_support_shift.pdf")
    plt.close(fig)

    (output_dir / "eda_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    logger.success(
        f"Wrote 4 EDA figures to {figures} and stats to {output_dir / 'eda_stats.json'}"
    )


def _log_bins(lo: int, hi: int, n: int = 30):
    import numpy as np

    return np.logspace(np.log10(max(lo, 1)), np.log10(hi), n)


def _gini(x) -> float:
    import numpy as np

    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


if __name__ == "__main__":
    app()
