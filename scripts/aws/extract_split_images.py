"""Extract one official WILDS split's images from the S3 shard tars to the local raw dir.

Streams every shard once (never stores non-matching bytes) and writes matching members
into data/raw/iwildcam_v2.0/train/, the layout the WILDS library expects. Built for the
A7 fallback (zero-shot evaluator anchor on the official val split) on a workstation that
cannot hold the full 15 GB dataset.
"""

import subprocess
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from iwild.config import RAW_DATA_DIR
from iwild.eval.slices import _iter_shard_members

app = typer.Typer()

DEFAULT_METADATA = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"


@app.command()
def main(
    split: str = typer.Option("val", "--split", help="official split name in metadata.csv"),
    metadata: Path = typer.Option(DEFAULT_METADATA, "--metadata"),
    images_dir: Path = typer.Option(
        RAW_DATA_DIR / "iwildcam_v2.0" / "train",
        "--images-dir",
        help="WILDS keeps every split's images in iwildcam_v2.0/train/",
    ),
    shards_prefix: str = typer.Option(
        "s3://iwild-g30-908768512508/data/shards/", "--shards-prefix"
    ),
):
    """Stream all shards; write the requested split's images flat into images_dir."""
    meta = pd.read_csv(metadata)
    wanted = set(meta.loc[meta["split"] == split, "filename"])
    logger.info(f"split '{split}': {len(wanted)} images to extract")

    images_dir.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in images_dir.glob("*.jpg")}
    todo = wanted - have
    logger.info(f"{len(have & wanted)} already present; {len(todo)} to fetch")
    if not todo:
        logger.success("nothing to do")
        return

    listing = subprocess.run(
        ["aws", "s3", "ls", shards_prefix], capture_output=True, text=True, check=True
    )
    shards = [
        shards_prefix + line.split()[-1]
        for line in listing.stdout.splitlines()
        if line.split()[-1].endswith(".tar")
    ]
    written = 0
    for si, shard in enumerate(shards):
        if not todo:
            break
        for name, blob in _iter_shard_members(shard):
            if name in todo:
                (images_dir / name).write_bytes(blob)
                todo.discard(name)
                written += 1
                if written % 2000 == 0:
                    logger.info(f"{written} written; {len(todo)} still missing")
        logger.info(f"shard {si + 1}/{len(shards)} done; {written} written so far")
    assert not todo, f"{len(todo)} images never appeared in the shards (e.g. {sorted(todo)[:3]})"
    logger.success(f"extracted {written} '{split}' images into {images_dir}")


if __name__ == "__main__":
    app()
