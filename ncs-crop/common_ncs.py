"""Shared helpers for the ncs-crop notebooks (platform-agnostic: Molab / Colab / Kaggle / local).

Mirrors the crop-clip notebooks' contract: clone the team repo, ensure the dataset and the
small loop artifacts exist, keep runs resumable, keep W&B optional, and leave a JSON summary
per notebook. Everything heavy goes through the repo's tested CLIs (iwild.data.build_boxes,
iwild.data.build_crop_index, iwild.modeling.cell_train, scripts/g0_crop_gate.py) so a notebook
run and an AWS run produce the same artifacts.

Typical first cell of every notebook:

    import common_ncs as cn
    REPO = cn.bootstrap()                 # clone/pull the team repo, cd into it
    cn.ensure_dataset()                   # public iWildCam v2.0 download if absent (~12 GB once)
    cn.ensure_night_flags()               # rebuild night/slab flags from metadata + slabs.json
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_URL = "https://github.com/rnjema/idl-f26-g30-project.git"
REPO_BRANCH = "main"
NIGHT_HOURS = lambda h: h >= 19 or h <= 5  # noqa: E731  (verified against night_flags.csv 2026-11-30)


# --------------------------------------------------------------------------- platform
def work_root() -> Path:
    """Writable work dir that survives the platform's session model."""
    for cand in (os.environ.get("NCS_WORK_DIR"), "/content/drive/MyDrive/ncs-crop", "/kaggle/working/ncs-crop"):
        if cand and (Path(cand).exists() or cand == os.environ.get("NCS_WORK_DIR")):
            root = Path(cand)
            break
    else:
        root = Path.cwd() / "ncs-crop-work"
    root.mkdir(parents=True, exist_ok=True)
    return root


def parse_shard(spec: str) -> tuple[int, int]:
    """'i/n' -> (i, n): this machine runs every n-th chunk starting at i (crop-clip pattern)."""
    i, n = (int(x) for x in spec.split("/"))
    assert 0 <= i < n, f"bad shard {spec!r}"
    return i, n


def chunk_ranges(total: int, size: int, shard_id: int = 0, n_shards: int = 1) -> list[tuple[int, int, int]]:
    """[(chunk_id, start, stop)] for this shard."""
    out = []
    for cid, start in enumerate(range(0, total, size)):
        if cid % n_shards == shard_id:
            out.append((cid, start, min(start + size, total)))
    return out


# --------------------------------------------------------------------------- repo + data
def bootstrap(repo_dir: Path | None = None, ref: str | None = None) -> Path:
    """Clone (or update) the team repo and chdir into it. Returns the repo path."""
    repo = Path(repo_dir or os.environ.get("NCS_REPO_DIR", Path.cwd() / "idl-f26-g30-project"))
    if (repo / ".git").is_dir():
        subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=False)
    elif (Path.cwd() / "iwild").is_dir():  # already inside a clone (local dev)
        repo = Path.cwd()
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-b", REPO_BRANCH, REPO_URL, str(repo)], check=True)
    if ref:
        subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", ref], check=False)
        subprocess.run(["git", "-C", str(repo), "checkout", ref], check=True)
    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    print(f"repo: {repo} @ {git_sha(repo)}")
    return repo


def git_sha(repo: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def ensure_dataset() -> Path:
    """Public iWildCam v2.0 download via the repo CLI if metadata.csv is absent (~12 GB once)."""
    from iwild.config import RAW_DATA_DIR

    meta = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"
    if meta.exists():
        print(f"dataset present: {meta}")
        return RAW_DATA_DIR / "iwildcam_v2.0"
    print("downloading iWildCam v2.0 (public bundle, ~12 GB — once per machine)...")
    subprocess.run([sys.executable, "iwild/dataset.py", "download"], check=True)
    subprocess.run([sys.executable, "iwild/dataset.py", "verify"], check=True)
    return RAW_DATA_DIR / "iwildcam_v2.0"


def ensure_night_flags() -> Path:
    """Rebuild night_flags.csv (filename, slab, night_dt) if absent.

    Rule verified against the team's canonical file on 2026-11-30: night = camera-clock hour
    >= 19 or <= 5; slab comes from slabs.json (committed in the repo) via metadata location.
    """
    import pandas as pd

    from iwild.config import INTERIM_DATA_DIR, RAW_DATA_DIR

    out = INTERIM_DATA_DIR / "loop" / "night_flags.csv"
    if out.exists():
        print(f"night flags present: {out}")
        return out
    meta = pd.read_csv(RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv")
    slabs = json.loads((INTERIM_DATA_DIR / "loop" / "slabs.json").read_text())["slabs"]
    cam2slab = {cam: name for name, cams in slabs.items() for cam in cams}
    hour = pd.to_datetime(meta["datetime"], errors="coerce").dt.hour
    flags = pd.DataFrame(
        {
            "filename": meta["filename"],
            "slab": meta["location"].map(cam2slab),
            "night_dt": hour.map(NIGHT_HOURS),
        }
    )
    assert flags["slab"].notna().all(), "cameras missing from slabs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    flags.to_csv(out, index=False)
    print(f"night flags rebuilt -> {out} (night share {flags['night_dt'].mean():.3f})")
    return out


def s3_pull(key: str, dest: Path, bucket: str = "iwild-g30-908768512508") -> bool:
    """Best-effort pull of a team artifact from S3 (works only with AWS credentials)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["aws", "s3", "cp", f"s3://{bucket}/{key}", str(dest)],
                        capture_output=True).returncode
    if rc == 0:
        print(f"pulled s3://{bucket}/{key} -> {dest}")
    return rc == 0


# --------------------------------------------------------------------------- wandb + summary
def wandb_run(name: str, config: dict, enabled: bool = True):
    """Optional W&B run on the team server; returns the run or None."""
    if not enabled or not os.environ.get("WANDB_API_KEY"):
        print("W&B disabled (no key); results are still saved locally.")
        return None
    import wandb

    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    return wandb.init(project=os.environ.get("WANDB_PROJECT", "iwilds"),
                      entity=os.environ.get("WANDB_ENTITY"), name=name, config=config)


def write_summary(nb_name: str, payload: dict, work: Path | None = None) -> Path:
    """One JSON summary per notebook run (the crop-clip reporting contract)."""
    root = work or work_root()
    out = root / f"{nb_name}_summary.json"
    payload = {"notebook": nb_name, "timestamp": datetime.now(timezone.utc).isoformat(), **payload}
    out.write_text(json.dumps(payload, indent=2))
    print(f"summary -> {out}")
    return out
