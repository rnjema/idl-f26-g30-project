"""iwild.data — data-product builders for the NCS program.

Currently hosts WP0.5 (NCS-GAP-1): the detector-boxes cache consumed by the ``winner+crop`` arm.

- ``build_boxes``: detector interface (:class:`Detector`), the import-guarded MegaDetector v5
  backend and the NON-SCIENTIFIC dummy smoke backend, the engine-guarded parquet IO shim, and the
  ``python -m iwild.data.build_boxes`` CLI that writes ``boxes.parquet`` (schema ``boxes/v1``).
- ``check_boxes``: the ``python -m iwild.data.check_boxes`` coverage/integrity gate that must pass
  (``--require-coverage 1.0``) before any crop arm trains (compendium §3).

Re-exports are lazy (PEP 562) so ``python -m iwild.data.build_boxes`` does not import the module
twice (once via the package, once via runpy).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iwild.data.build_boxes import (
        BOX_COLUMNS,
        COORD_COLUMNS,
        SCHEMA_VERSION,
        Detection,
        Detector,
        DetectorDependencyError,
        DummyDetector,
        MegaDetectorV5,
        ParquetEngineError,
        make_detector,
        read_parquet,
        read_parquet_metadata,
        sha256_file,
        write_json_atomic,
        write_parquet_atomic,
    )

__all__ = [
    "BOX_COLUMNS",
    "COORD_COLUMNS",
    "SCHEMA_VERSION",
    "Detection",
    "Detector",
    "DetectorDependencyError",
    "DummyDetector",
    "MegaDetectorV5",
    "ParquetEngineError",
    "make_detector",
    "read_parquet",
    "read_parquet_metadata",
    "sha256_file",
    "write_json_atomic",
    "write_parquet_atomic",
]


def __getattr__(name: str):
    if name in __all__:
        from iwild.data import build_boxes

        return getattr(build_boxes, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
