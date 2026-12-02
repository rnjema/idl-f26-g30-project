"""WP0.5 detector-boxes builder (NCS-GAP-1; gap_specs.md §4).

Runs an animal detector over the extracted iWildCam images listed in ``metadata.csv`` and caches
one box record per image to ``boxes.parquet`` (schema ``boxes/v1``), keyed by ``filename``. The
``winner+crop`` arm (Trial 2a, Phase 2) consumes this cache and must not train until
``python -m iwild.data.check_boxes --require-coverage 1.0`` passes (compendium §3: "the
detector-crop arm must not run until a coverage assertion confirms every training image has a
cached box record or an explicit empty-frame flag").

Backends (``--detector``):

- ``megadetector`` — MegaDetector v5, the scientific backend. Import-guarded: the detector
  package is a new third-party dependency whose adoption is team decision D-1 (dependency
  register, gap_specs.md §8). Until it lands, constructing this backend raises
  :class:`DetectorDependencyError` naming the exact pin to approve and the weights to fetch.
- ``dummy`` — deterministic center-box / empty-frame heuristic for CPU smoke tests only.
  NON-SCIENTIFIC: its output must never feed a real arm; every parquet it writes is marked
  ``non_scientific=true`` in the file metadata and the CLI logs a loud warning.

Examples:
    python -m iwild.data.build_boxes --out $IWILD_DATA_DIR/interim/loop/boxes.parquet
    python -m iwild.data.build_boxes --detector dummy --limit 50 --out /tmp/boxes.parquet
"""

import hashlib
import json
import os
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from tqdm import tqdm

from iwild.config import INTERIM_DATA_DIR, MODELS_DIR, PROJ_ROOT, RAW_DATA_DIR

app = typer.Typer()

SCHEMA_VERSION = "boxes/v1"
BOX_COLUMNS = [
    "filename",
    "split",
    "has_box",
    "is_empty",
    "x1",
    "y1",
    "x2",
    "y2",
    "confidence",
    "category",
    "n_detections",
    "detector",
]
COORD_COLUMNS = ["x1", "y1", "x2", "y2"]
ANIMAL_CATEGORY = 1  # MegaDetector convention: 1=animal, 2=person, 3=vehicle
VALID_CATEGORIES = (1, 2, 3)

DEFAULT_IMAGES_ROOT = RAW_DATA_DIR / "iwildcam_v2.0" / "train"
DEFAULT_METADATA = RAW_DATA_DIR / "iwildcam_v2.0" / "metadata.csv"
DEFAULT_OUT = INTERIM_DATA_DIR / "loop" / "boxes.parquet"
DEFAULT_SPLITS = "train,val"  # T stays out of the default scope (golden rule 1)
DEFAULT_CONF_THRESHOLD = 0.2  # standard MegaDetector animal-box floor
METADATA_PREFIX = "iwild_boxes/"

_MEGADETECTOR_RELEASE = "https://github.com/agentmorris/MegaDetector/releases/download/v5.0"
MD_VARIANTS = {
    "mdv5a": {
        "alias": "MDV5A",
        "weights": "md_v5a.0.0.pt",
        "url": f"{_MEGADETECTOR_RELEASE}/md_v5a.0.0.pt",
    },
    "mdv5b": {
        "alias": "MDV5B",
        "weights": "md_v5b.0.0.pt",
        "url": f"{_MEGADETECTOR_RELEASE}/md_v5b.0.0.pt",
    },
}
DEFAULT_WEIGHTS_DIR = MODELS_DIR / "megadetector"

PARQUET_INSTALL_HINT = (
    "No parquet engine available. Approve and install the pinned engine (D-1 companion, see "
    "reports/ascollab/readiness/boxes_builder.md):\n"
    "    pip install 'pyarrow==17.0.0'\n"
    "(pyarrow <= 17.x is the newest line compatible with the repo's numpy<2 pin; pyarrow >= 18 "
    "requires numpy >= 2. fastparquet is accepted as a fallback engine but is untested here.)"
)

MEGADETECTOR_INSTALL_HINT = (
    "The 'megadetector' backend needs the MegaDetector package, which is NOT installed — its "
    "adoption is team decision D-1 (gap_specs.md §8; reports/ascollab/readiness/boxes_builder.md). "
    "Do not install it on the workstation without team sign-off; prefer the Modal image.\n"
    "Pin to approve (Python 3.12-compatible line):\n"
    "    pip install 'megadetector==10.0.24'\n"
    "(pulls ultralytics-yolov5==0.1.1, opencv-python and an mkl==2024.0 pin — reconcile with the "
    "pinned cu128 torch stack before approving; the 5.0.x line is NOT an option, it requires "
    "Python < 3.12). Weights are NOT auto-downloaded by this builder; fetch once and place under "
    f"{DEFAULT_WEIGHTS_DIR}/:\n"
    f"    {MD_VARIANTS['mdv5a']['url']}\n"
    f"    {MD_VARIANTS['mdv5b']['url']}\n"
    "The alternative D-1 options (precomputed LILA boxes; PytorchWildlife==1.3.1) are written up "
    "in reports/ascollab/readiness/boxes_builder.md."
)


class ParquetEngineError(RuntimeError):
    """Raised when neither pyarrow nor fastparquet is importable."""


class DetectorDependencyError(RuntimeError):
    """Raised when a detector backend's third-party package or weights are missing."""


# ---------------------------------------------------------------------------
# Parquet IO shim (engine-guarded; pyarrow is the pinned engine, see D-1 note)
# ---------------------------------------------------------------------------


def _parquet_engine() -> str:
    try:
        import pyarrow  # noqa: F401

        return "pyarrow"
    except ImportError:
        pass
    try:
        import fastparquet  # noqa: F401

        return "fastparquet"
    except ImportError:
        raise ParquetEngineError(PARQUET_INSTALL_HINT) from None


def write_parquet_atomic(df: pd.DataFrame, path: Path, metadata: dict[str, str]) -> None:
    """Write ``df`` to ``path`` atomically (tmp file + os.replace) with schema metadata."""
    engine = _parquet_engine()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        if engine == "pyarrow":
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pandas(df, preserve_index=False)
            md = dict(table.schema.metadata or {})
            md.update({f"{METADATA_PREFIX}{k}".encode(): v.encode() for k, v in metadata.items()})
            table = table.replace_schema_metadata(md)
            pq.write_table(table, tmp, compression="snappy")
        else:  # fastparquet fallback — untested in this build; pyarrow is the pinned engine
            import fastparquet

            fastparquet.write(
                str(tmp),
                df,
                file_scheme="single",
                compression="SNAPPY",
                key_value_metadata={f"{METADATA_PREFIX}{k}": v for k, v in metadata.items()},
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_parquet(path: Path) -> pd.DataFrame:
    engine = _parquet_engine()
    if engine == "pyarrow":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pandas()
    import fastparquet

    return fastparquet.ParquetFile(str(path)).to_pandas()


def read_parquet_metadata(path: Path) -> dict[str, str]:
    """Return the ``iwild_boxes/*`` schema metadata of a boxes parquet (prefix stripped)."""
    engine = _parquet_engine()
    if engine == "pyarrow":
        import pyarrow.parquet as pq

        raw = pq.read_schema(path).metadata or {}
    else:
        import fastparquet

        raw = fastparquet.ParquetFile(str(path)).key_value_metadata or {}
    out = {}
    for key, value in raw.items():
        key = key.decode() if isinstance(key, bytes) else str(key)
        value = value.decode() if isinstance(value, bytes) else str(value)
        if key.startswith(METADATA_PREFIX):
            out[key[len(METADATA_PREFIX) :]] = value
    return out


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(payload: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Detector interface + backends
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    """One raw detector output: normalized xyxy box in [0, 1], confidence, MD category."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    category: int


class Detector(ABC):
    """Detector backend interface: ``detect(image_path) -> list[Detection]``."""

    detector_id: str
    detector_version: str

    @property
    def weights_sha256(self) -> str:
        return ""

    @property
    def label(self) -> str:
        """Provenance string carried on every parquet row (``detector`` column)."""
        return f"{self.detector_id}@{self.detector_version}"

    @abstractmethod
    def detect(self, image_path: Path) -> list[Detection]:
        """Run detection on one image; return all raw detections above the backend's floor."""

    def detect_batch(self, image_paths: list[Path]) -> list[list[Detection]]:
        return [self.detect(path) for path in image_paths]


class DummyDetector(Detector):
    """Deterministic center-box / empty-frame heuristic. NON-SCIENTIFIC — smoke tests only.

    The decision is a pure function of the image bytes (sha256), so reruns are bit-identical:
    digest[0] < 64 -> empty frame (no detections); otherwise one centered animal box whose size
    and confidence derive from the remaining digest bytes.
    """

    detector_id = "dummy-centerbox"
    detector_version = "0.1.0"

    def detect(self, image_path: Path) -> list[Detection]:
        digest = hashlib.sha256(Path(image_path).read_bytes()).digest()
        if digest[0] < 64:  # ~25% of images: explicit empty-frame path
            return []
        confidence = 0.5 + digest[1] / 512.0  # [0.5, 1.0)
        half = 0.10 + digest[2] / 2550.0  # box half-size in [0.10, 0.20)
        cx = 0.5 + (digest[3] - 128) / 2560.0  # center jitter within +/- 0.05
        cy = 0.5 + (digest[4] - 128) / 2560.0
        return [
            Detection(
                x1=max(0.0, cx - half),
                y1=max(0.0, cy - half),
                x2=min(1.0, cx + half),
                y2=min(1.0, cy + half),
                confidence=min(confidence, 0.999),
                category=ANIMAL_CATEGORY,
            )
        ]


class MegaDetectorV5(Detector):
    """MegaDetector v5 backend (import-guarded; see D-1).

    Written against the current ``megadetector`` package API (``load_detector`` returning a model
    with ``generate_detections_one_image``); falls back to the legacy 5.0.x
    ``run_detector_with_filename`` call shape if that is what is installed. Weights are loaded
    from a local file only (no auto-download) so the weights sha256 is pinned and auditable.
    """

    def __init__(
        self, variant: str = "mdv5a", weights_path: Path | None = None, device: str = "auto"
    ):
        if variant not in MD_VARIANTS:
            raise typer.BadParameter(f"--md-variant must be one of {sorted(MD_VARIANTS)}")
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hide GPUs before torch is imported
        try:
            from megadetector.detection import run_detector
        except ImportError as exc:
            raise DetectorDependencyError(MEGADETECTOR_INSTALL_HINT) from exc

        spec = MD_VARIANTS[variant]
        weights_path = (
            Path(weights_path) if weights_path else DEFAULT_WEIGHTS_DIR / spec["weights"]
        )
        if not weights_path.exists():
            raise DetectorDependencyError(
                f"MegaDetector weights not found at {weights_path}. Fetch them once:\n"
                f"    mkdir -p {weights_path.parent}\n"
                f"    curl -L -o {weights_path} {spec['url']}\n"
                "then re-run; the weights sha256 is recorded in the parquet metadata so a weights "
                "swap is a visible deviation (gap_specs.md §4.3 determinism rule)."
            )
        self.detector_id = f"megadetector-{variant}"
        self.detector_version = _package_version("megadetector")
        self.variant = variant
        self._weights_path = weights_path
        self._weights_sha256 = sha256_file(weights_path)
        self._run_detector = run_detector
        self._model = run_detector.load_detector(str(weights_path))
        logger.info(
            f"Loaded MegaDetector {spec['alias']} from {weights_path} "
            f"(sha256={self._weights_sha256[:12]}...)"
        )

    @property
    def weights_sha256(self) -> str:
        return self._weights_sha256

    def detect(self, image_path: Path) -> list[Detection]:
        if hasattr(self._model, "generate_detections_one_image"):  # megadetector >= 10 API
            from PIL import Image

            with Image.open(image_path) as image:
                result = self._model.generate_detections_one_image(image.convert("RGB"))
        else:  # legacy megadetector 5.0.x API
            result = self._run_detector.run_detector_with_filename(self._model, str(image_path))
        detections = []
        for det in result.get("detections", []):
            x, y, w, h = (float(v) for v in det["bbox"])  # MD bbox is normalized xywh
            detections.append(
                Detection(
                    x1=min(max(x, 0.0), 1.0),
                    y1=min(max(y, 0.0), 1.0),
                    x2=min(max(x + w, 0.0), 1.0),
                    y2=min(max(y + h, 0.0), 1.0),
                    confidence=float(det["conf"]),
                    category=int(det["category"]),
                )
            )
        return detections


def _package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unknown"


PW_INSTALL_HINT = (
    "The 'mdv6' variant needs PytorchWildlife (D-1 option b2, deviation log 2026-11-29). "
    "Install job-level only, never in the workstation env:\n"
    "    pip install 'PytorchWildlife>=1.2.0'\n"
    "Weights auto-download on first load; their sha256 is hashed from the local cache and "
    "recorded in the parquet metadata like every other detector."
)


class MegaDetectorV6PW(Detector):
    """MegaDetector v6 via PytorchWildlife (D-1 option b2).

    Written defensively against the PW 1.x detection API (`single_image_detection` returning
    normalized xyxy rows); the 1k-image comparison run in crop-clip/05_mdv6_boxes.ipynb is its
    live validation, same pattern as the MDv5 adapter. Weights auto-download once; the cached
    file is hashed so a weights swap stays a visible deviation.
    """

    def __init__(self, variant: str = "mdv6", device: str = "auto"):
        try:
            import torch  # noqa: F401
            from PytorchWildlife.models import detection as pw_detection
        except ImportError as exc:
            raise DetectorDependencyError(PW_INSTALL_HINT) from exc

        self.detector_id = f"megadetector-{variant}-pw"
        self.detector_version = _package_version("PytorchWildlife")
        self.variant = variant
        dev = "cuda" if (device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
        self._model = pw_detection.MegaDetectorV6(device=dev)
        self._weights_path, self._weights_sha256 = self._locate_weights()
        logger.info(
            f"Loaded {self.detector_id} ({self.detector_version}) on {dev}; "
            f"weights {self._weights_path} sha256={self._weights_sha256[:12]}..."
        )

    @staticmethod
    def _locate_weights() -> tuple[str, str]:
        import glob

        cands = []
        for pat in ("~/.cache/**/*.pt", "~/.cache/**/*.pth", "~/.torch/**/*.pt"):
            cands += glob.glob(os.path.expanduser(pat), recursive=True)
        named = [c for c in cands if "md" in Path(c).name.lower() or "mega" in c.lower()]
        if named:
            cands = named  # prefer name-matched weights; else newest checkpoint of any name
        if not cands:
            return "", ""
        newest = max(cands, key=os.path.getmtime)
        return newest, sha256_file(Path(newest))

    @property
    def weights_sha256(self) -> str:
        return self._weights_sha256

    def detect(self, image_path: Path) -> list[Detection]:
        import numpy as np

        result = self._model.single_image_detection(str(image_path))
        if not isinstance(result, dict):
            return []
        # PW 1.3.1 returns a dict: 'detections' is a supervision.Detections object
        # (pixel xyxy + confidence + class_id arrays), 'normalized_coords' is a list of
        # normalized xyxy rows, 'labels' is ['animal 0.85', ...]. Prefer normalized_coords
        # (no image-size dependency); fall back to scaling pixel xyxy by the image size.
        coords = result.get("normalized_coords")
        det_obj = result.get("detections")
        confs = getattr(det_obj, "confidence", None)
        class_ids = getattr(det_obj, "class_id", None)
        labels = result.get("labels") or []
        if coords is None and det_obj is not None and getattr(det_obj, "xyxy", None) is not None:
            from PIL import Image

            with Image.open(image_path) as im:
                w, h = im.size
            coords = [
                [x1 / w, y1 / h, x2 / w, y2 / h]
                for x1, y1, x2, y2 in np.asarray(det_obj.xyxy, dtype=float).reshape(-1, 4)
            ]
        if coords is None:
            return []
        label_map = {"animal": 1, "person": 2, "vehicle": 3, "human": 2}
        detections = []
        for i, row in enumerate(coords):
            x1, y1, x2, y2 = (float(v) for v in np.asarray(row, dtype=float).ravel()[:4])
            conf = (
                float(np.asarray(confs).ravel()[i])
                if confs is not None and i < len(confs)
                else 1.0
            )
            cat = ANIMAL_CATEGORY
            if labels and i < len(labels):
                cat = label_map.get(str(labels[i]).split()[0].lower(), ANIMAL_CATEGORY)
            elif class_ids is not None and i < len(class_ids):
                cid = int(np.asarray(class_ids).ravel()[i])
                cat = (
                    cid + 1 if cid in (0, 1, 2) else ANIMAL_CATEGORY
                )  # PW: 0=animal,1=person,2=vehicle
            detections.append(
                Detection(
                    x1=min(max(x1, 0.0), 1.0),
                    y1=min(max(y1, 0.0), 1.0),
                    x2=min(max(x2, 0.0), 1.0),
                    y2=min(max(y2, 0.0), 1.0),
                    confidence=min(max(conf, 0.0), 1.0),
                    category=cat if cat in VALID_CATEGORIES else ANIMAL_CATEGORY,
                )
            )
        return detections


def make_detector(name: str, *, variant: str, weights: Path | None, device: str) -> Detector:
    if name == "dummy":
        logger.warning(
            "NON-SCIENTIFIC dummy detector selected — output is for smoke tests only and is "
            "marked non_scientific=true in the parquet metadata."
        )
        return DummyDetector()
    if name == "megadetector":
        if variant == "mdv6":
            return MegaDetectorV6PW(variant=variant, device=device)
        return MegaDetectorV5(variant=variant, weights_path=weights, device=device)
    raise typer.BadParameter(f"--detector must be 'megadetector' or 'dummy', got {name!r}")


# ---------------------------------------------------------------------------
# Box records
# ---------------------------------------------------------------------------


def _record_for(
    filename: str, split: str, detections: list[Detection], conf_threshold: float, label: str
) -> dict:
    """Collapse raw detections to the one-row-per-image boxes/v1 record."""
    animals = [
        d for d in detections if d.category == ANIMAL_CATEGORY and d.confidence >= conf_threshold
    ]
    if animals:
        best = max(animals, key=lambda d: d.confidence)
        return {
            "filename": filename,
            "split": split,
            "has_box": True,
            "is_empty": False,
            "x1": best.x1,
            "y1": best.y1,
            "x2": best.x2,
            "y2": best.y2,
            "confidence": best.confidence,
            "category": best.category,
            "n_detections": len(detections),
            "detector": label,
        }
    return {
        "filename": filename,
        "split": split,
        "has_box": False,
        "is_empty": True,
        "x1": None,
        "y1": None,
        "x2": None,
        "y2": None,
        "confidence": None,
        "category": None,
        "n_detections": len(detections),
        "detector": label,
    }


def _to_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=BOX_COLUMNS)
    return df.astype(
        {
            "filename": "string",
            "split": "string",
            "has_box": "bool",
            "is_empty": "bool",
            "x1": "Float32",
            "y1": "Float32",
            "x2": "Float32",
            "y2": "Float32",
            "confidence": "Float32",
            "category": "Int8",
            "n_detections": "int16",
            "detector": "string",
        }
    )


def assert_frame_valid(df: pd.DataFrame) -> None:
    """Build-side invariant check on the full boxes frame before every atomic write."""
    assert list(df.columns) == BOX_COLUMNS, f"columns {list(df.columns)} != boxes/v1 schema"
    assert df["filename"].notna().all(), "null filename"
    assert df["filename"].is_unique, "duplicate filenames in boxes frame"
    both = df["has_box"] == df["is_empty"]
    assert not both.any(), f"has_box XOR is_empty violated on {int(both.sum())} rows"
    boxed = df[df["has_box"]]
    coords = boxed[COORD_COLUMNS]
    assert coords.notna().all().all(), "has_box row with null coordinates"
    in_range = ((coords >= 0.0) & (coords <= 1.0)).all().all()
    assert in_range, "has_box row with coordinates outside [0, 1]"
    assert (boxed["x2"] > boxed["x1"]).all() and (
        boxed["y2"] > boxed["y1"]
    ).all(), "degenerate box"
    assert boxed["confidence"].between(0.0, 1.0).all(), "confidence outside [0, 1]"
    empty = df[df["is_empty"]]
    assert empty[COORD_COLUMNS].isna().all().all(), "is_empty row carrying coordinates"
    assert (df["n_detections"] >= 0).all(), "negative n_detections"


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, cwd=PROJ_ROOT
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Multiprocess detection (--workers > 1): one model copy per worker process,
# results flow back to the single writer in the main process (resume/provenance
# semantics unchanged). Threads are not used: a shared model under the GIL with
# per-process OMP pools oversubscribes the vCPUs for no real gain.
# ---------------------------------------------------------------------------

_WORKER_DETECTOR: Detector | None = None


def _worker_init(name: str, variant: str, weights: str | None, device: str, threads: int) -> None:
    """Pool initializer (spawn context): cap OMP/MKL threads, then load the model."""
    global _WORKER_DETECTOR
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    _WORKER_DETECTOR = make_detector(
        name, variant=variant, weights=Path(weights) if weights else None, device=device
    )


def _worker_detect(item: tuple[str, str]) -> tuple[str, list[Detection]]:
    fn, path = item
    assert _WORKER_DETECTOR is not None, "worker detector not initialised"
    return fn, _WORKER_DETECTOR.detect(Path(path))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@app.command()
def build_boxes(
    images_root: Path = DEFAULT_IMAGES_ROOT,
    metadata: Path = DEFAULT_METADATA,
    out: Path = DEFAULT_OUT,
    splits: str = DEFAULT_SPLITS,
    detector: str = "megadetector",
    md_variant: str = "mdv5a",
    weights: Path | None = None,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    batch_size: int = 64,
    device: str = "auto",
    limit: int | None = None,
    flush_every: int = 10_000,
    workers: int = 1,
    worker_threads: int = 0,
):
    """Detect animal boxes for every metadata image in --splits and cache to boxes.parquet.

    Resumable: filenames already present in an existing --out parquet are skipped, and the file
    is re-written atomically every --flush-every images, so a killed job loses at most one flush.
    With --workers N > 1, N spawn-context worker processes each load their own model copy
    (--worker-threads caps each worker's OMP/MKL threads; 0 = cpu_count // workers) and the
    main process stays the single writer.
    """
    split_list = [s.strip() for s in splits.split(",") if s.strip()]
    if not split_list:
        raise typer.BadParameter("--splits selected no splits")
    if "test" in split_list:
        logger.warning(
            "Split 'test' (slab T) is in scope. Boxes are label-free, but T contact is locked-eval "
            "discipline (golden rule 1): record this scope change in the deviation log."
        )

    meta = pd.read_csv(metadata)
    unknown = set(split_list) - set(meta["split"].unique())
    assert not unknown, f"--splits {sorted(unknown)} not present in {metadata}"
    scope = meta.loc[meta["split"].isin(split_list), ["filename", "split"]]
    assert scope["filename"].is_unique, "metadata.csv has duplicate filenames in scope"
    logger.info(f"Scope: {len(scope)} images across splits {split_list}")

    paths = {fn: images_root / fn for fn in scope["filename"]}
    missing = [fn for fn, p in paths.items() if not p.exists()]
    if missing:
        logger.error(
            f"{len(missing)} in-scope images missing under {images_root} "
            f"(e.g. {missing[:3]}). Extract the dataset or fix --images-root; refusing to build "
            "a partial cache silently."
        )
        raise typer.Exit(code=1)

    try:
        det = make_detector(detector, variant=md_variant, weights=weights, device=device)
    except DetectorDependencyError as exc:
        logger.error(str(exc))
        raise typer.Exit(code=1) from exc

    existing = None
    done: set[str] = set()
    if out.exists():
        try:
            existing = read_parquet(out)
            prior = read_parquet_metadata(out)
        except ParquetEngineError as exc:
            logger.error(str(exc))
            raise typer.Exit(code=1) from exc
        for key, current in (
            ("detector_id", det.detector_id),
            ("detector_version", det.detector_version),
            ("conf_threshold", str(conf_threshold)),
            ("schema_version", SCHEMA_VERSION),
        ):
            if prior.get(key) != current:
                logger.error(
                    f"Resume provenance mismatch on {key!r}: parquet has {prior.get(key)!r}, this "
                    f"run has {current!r}. A mixed-provenance cache is invalid — delete {out} or "
                    "pass a different --out."
                )
                raise typer.Exit(code=1)
        done = set(existing["filename"])
        logger.info(f"Resuming: {len(done)} of {len(scope)} images already cached in {out}")

    todo = [fn for fn in scope["filename"] if fn not in done]
    if limit is not None:
        todo = todo[:limit]
    logger.info(
        f"To detect: {len(todo)} images (batch_size={batch_size}, flush_every={flush_every})"
    )

    file_metadata = {
        "schema_version": SCHEMA_VERSION,
        "detector_id": det.detector_id,
        "detector_version": det.detector_version,
        "detector_label": det.label,
        "weights_sha256": det.weights_sha256,
        "conf_threshold": str(conf_threshold),
        "splits": ",".join(split_list),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata_csv_sha256": sha256_file(metadata),
        "git_sha": _git_sha(),
        "non_scientific": "true" if isinstance(det, DummyDetector) else "false",
    }

    def flush(pending: list[dict]) -> None:
        nonlocal existing
        if not pending:
            return
        new_df = _to_frame(pending)
        merged = new_df if existing is None else pd.concat([existing, new_df], ignore_index=True)
        merged = merged[BOX_COLUMNS]
        assert_frame_valid(merged)
        try:
            write_parquet_atomic(merged, out, file_metadata)
        except ParquetEngineError as exc:
            logger.error(str(exc))
            raise typer.Exit(code=1) from exc
        existing = merged
        logger.info(f"Flushed {len(merged)} rows to {out}")

    pending: list[dict] = []
    split_of = dict(zip(scope["filename"], scope["split"]))
    with tqdm(total=len(todo), desc=f"detect [{det.label}]", unit="img") as pbar:
        if workers > 1:
            import multiprocessing as mp

            threads = worker_threads or max(1, (os.cpu_count() or 1) // workers)
            logger.info(f"Multiprocess detection: {workers} workers x {threads} threads")
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                workers,
                initializer=_worker_init,
                initargs=(
                    detector,
                    md_variant,
                    str(weights) if weights else None,
                    device,
                    threads,
                ),
            ) as pool:
                for fn, dets in pool.imap_unordered(
                    _worker_detect, ((fn, str(paths[fn])) for fn in todo), chunksize=8
                ):
                    pending.append(_record_for(fn, split_of[fn], dets, conf_threshold, det.label))
                    pbar.update(1)
                    if len(pending) >= flush_every:
                        flush(pending)
                        pending = []
        else:
            for start in range(0, len(todo), batch_size):
                chunk = todo[start : start + batch_size]
                results = det.detect_batch([paths[fn] for fn in chunk])
                for fn, dets in zip(chunk, results):
                    pending.append(_record_for(fn, split_of[fn], dets, conf_threshold, det.label))
                pbar.update(len(chunk))
                if len(pending) >= flush_every:
                    flush(pending)
                    pending = []
    flush(pending)

    if existing is None:
        logger.error("Nothing written (empty scope or --limit 0); no parquet produced.")
        raise typer.Exit(code=1)
    n_box = int(existing["has_box"].sum())
    logger.success(
        f"boxes.parquet complete: {len(existing)} rows ({n_box} with box, "
        f"{len(existing) - n_box} empty-frame) at {out}"
    )


if __name__ == "__main__":
    app()
