"""G0-style zero-shot crop gate (team-design reporting): whole photos vs MegaDetector crops
with the zero-shot CLIP ViT-B/16 anchor, on the official OOD val split (= V-dev ∪ V-cal;
T never touched).

Mirrors the Crop-CLIP notebooks' G0 table (02_crops §4) so the lanes report consistently:
families ``whole`` / ``whole + MD empty`` / ``crop`` over a detector-confidence grid, each with
allow_empty on/off, macro-F1 in percentage points, plus day/night light slices and the
GO/NO-GO verdict (best crop within G0_MARGIN of best whole). Differences from the team G0,
by design: our cache floor is conf >= 0.2 (their grid starts at 0.1), our crops come from the
cross-checked crop index (p=0.1 padded, best animal box per photo), and the model is the A7
zero-shot anchor (CLIP ViT-B/16), not DFN ViT-H.

Run from the repo root:
    python scripts/g0_crop_gate.py
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import typer
from loguru import logger
from PIL import Image
from tqdm import tqdm

from iwild.config import INTERIM_DATA_DIR, MODELS_DIR, RAW_DATA_DIR, REPORTS_DIR
from iwild.data.build_boxes import read_parquet
from iwild.eval.falsify_eval import macro_f1
from iwild.modeling.autoft_model import load_classifier

app = typer.Typer(help=__doc__.split("\n\n")[0], no_args_is_help=True)

EMPTY_Y = 0
TAU_GRID = [0.2, 0.3, 0.4, 0.5]  # cache floor is 0.2 (team grid starts at 0.1)
G0_MARGIN = 2.0  # macro-F1 points (team constant)
FAMILIES = ("whole", "whole + MD empty", "crop")


class _PhotoSet(torch.utils.data.Dataset):
    """Val photos, whole or cropped to the padded detector box, with model preprocessing."""

    def __init__(self, rows: pd.DataFrame, images_root: Path, preprocess, crop: bool):
        self.rows = rows.reset_index(drop=True)
        self.images_root = Path(images_root)
        self.preprocess = preprocess
        self.crop = crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        img = Image.open(self.images_root / "train" / r["filename"]).convert("RGB")
        if self.crop:
            w, h = img.size
            img = img.crop((int(r.x1 * w), int(r.y1 * h), int(r.x2 * w), int(r.y2 * h)))
        return self.preprocess(img)


@torch.no_grad()
def _encode(model, dataset, batch_size: int, device, desc: str) -> np.ndarray:
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True
    )
    out = []
    for x in tqdm(loader, desc=desc):
        logits, _, _, _ = model(x.to(device))
        out.append(logits.float().cpu())
    return torch.cat(out).numpy()


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    return 100 * macro_f1(y, pred, n_classes=182)


def _predict(family, tau, allow_empty, whole_logits, crop_logits, conf, n):
    if family == "whole":
        logits = whole_logits.copy()
        if not allow_empty:
            logits[:, EMPTY_Y] = -np.inf
        return logits.argmax(1)
    if family == "whole + MD empty":
        logits = whole_logits.copy()
        if not allow_empty:
            logits[:, EMPTY_Y] = -np.inf
        pred = logits.argmax(1)
        pred[conf < tau] = EMPTY_Y
        return pred
    # crop: classify the crop where the detector is confident, else predict empty
    pred = np.full(n, EMPTY_Y)
    keep = conf >= tau
    if keep.any():
        logits = crop_logits[keep].copy()
        if not allow_empty:
            logits[:, EMPTY_Y] = -np.inf
        pred[keep] = logits.argmax(1)
    return pred


@app.command()
def main(
    ckpt: Path = typer.Option(MODELS_DIR / "zeroshot" / "clip_vitb16_iwildcam.pt", "--ckpt"),
    batch_size: int = typer.Option(64, "--batch-size"),
    out: Path = typer.Option(
        REPORTS_DIR / "ascollab" / "results" / "g0_crop_gate_zeroshot.json", "--out"
    ),
):
    """Run the zero-shot G0 gate and write the team-shaped table."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_classifier(ckpt, device=device)
    model.eval()

    meta = pd.read_csv(RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv")
    val = meta[meta["split"] == "val"][["filename", "y"]].reset_index(drop=True)
    index = read_parquet(INTERIM_DATA_DIR / "loop" / "crop_index.parquet")
    index = index[index["split"] == "val"]
    night = pd.read_csv(INTERIM_DATA_DIR / "loop" / "night_flags.csv")[["filename", "night_dt"]]
    val = val.merge(
        index[["filename", "decision", "x1", "y1", "x2", "y2"]], on="filename", validate="1:1"
    ).merge(night, on="filename", validate="1:1")
    boxes = read_parquet(INTERIM_DATA_DIR / "loop" / "boxes.parquet")
    conf_map = boxes.set_index("filename")["confidence"]
    val["conf"] = val["filename"].map(conf_map).fillna(0.0).astype(float)

    y = val["y"].to_numpy()
    conf = val["conf"].to_numpy()
    is_night = val["night_dt"].to_numpy(dtype=bool)
    n = len(val)
    logger.info(f"G0 gate: {n} OOD-val photos ({int(is_night.sum())} night), device {device}")

    images_root = RAW_DATA_DIR / "iwildcam_v2.0"
    whole_logits = _encode(
        model,
        _PhotoSet(val, images_root, model.val_preprocess, crop=False),
        batch_size,
        device,
        "whole photos",
    )
    crop_rows = val[val["decision"] == "crop"].reset_index(drop=True)
    crop_logits_c = _encode(
        model,
        _PhotoSet(crop_rows, images_root, model.val_preprocess, crop=True),
        batch_size,
        device,
        "crops",
    )
    crop_logits = np.zeros((n, crop_logits_c.shape[1]), dtype=np.float32)
    crop_logits[val["decision"].to_numpy() == "crop"] = crop_logits_c

    rows = []
    for family in FAMILIES:
        for tau in (TAU_GRID if family != "whole" else [None]):
            for allow_empty in (True, False):
                pred = _predict(family, tau, allow_empty, whole_logits, crop_logits, conf, n)
                row = {
                    "family": family,
                    "tau": tau,
                    "pad": 0.1,
                    "rule": "best-box",
                    "allow_empty": allow_empty,
                    "macro_f1": round(_f1(y, pred), 2),
                    "day_f1": round(_f1(y[~is_night], pred[~is_night]), 2),
                    "night_f1": round(_f1(y[is_night], pred[is_night]), 2),
                }
                rows.append(row)
    table = pd.DataFrame(rows)
    best = table.sort_values("macro_f1", ascending=False).groupby("family", sort=False).head(1)
    best_whole = float(best.loc[best.family != "crop", "macro_f1"].max())
    best_crop = float(best.loc[best.family == "crop", "macro_f1"].max())
    go = bool(best_crop >= best_whole - G0_MARGIN)

    print("\n" + table.to_string(index=False))
    print("\nbest per family:\n" + best.to_string(index=False))
    print(
        f"\nG0: best crop {best_crop:.2f} vs best whole-photo {best_whole:.2f} macro F1 -> "
        + (
            "GO: crops are competitive (train the crop arm)"
            if go
            else "NO-GO: crops clearly worse at zero-shot"
        )
    )

    record = {
        "schema": "g0_crop_gate/v1 (team-design reporting: Crop-CLIP 02_crops section 4)",
        "model": "zero-shot CLIP ViT-B/16 (A7 anchor ckpt)",
        "split": "official OOD val = V-dev ∪ V-cal (14,961 photos; T untouched)",
        "crop_source": "crop_index.parquet (crosscheck-v1, pad 0.1, best animal box, conf>=0.2)",
        "tau_grid": TAU_GRID,
        "g0_margin": G0_MARGIN,
        "table": rows,
        "best_per_family": best.to_dict("records"),
        "g0_go": go,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    logger.success(f"G0 gate record -> {out}")


if __name__ == "__main__":
    app()
