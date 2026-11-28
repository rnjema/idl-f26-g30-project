"""Evaluation subpackage for the NCS falsification program (Compendium Section 8).

falsify_eval is the canonical logits -> results bundle (ported from
reports/ascollab/scaffold/falsify_eval.py, return contract unchanged); evaluate is the Typer
CLI: python -m iwild.eval.evaluate run|bootstrap|self-test.
"""

from iwild.eval.falsify_eval import (
    AGGREGATE_SCHEMA,
    RESULTS_SCHEMA,
    TAU_GRID,
    RunResult,
    adjust,
    camera_bootstrap_delta,
    camera_bootstrap_delta_seeded,
    camera_id_probe,
    eval_run,
    fit_tau_crossfit,
    macro_f1,
    noninferiority_readout,
    rankme,
    run_from_npz,
    superiority_readout,
    theta_eff_from_aa,
    write_bundle,
)

__all__ = [
    "AGGREGATE_SCHEMA",
    "RESULTS_SCHEMA",
    "TAU_GRID",
    "RunResult",
    "adjust",
    "camera_bootstrap_delta",
    "camera_bootstrap_delta_seeded",
    "camera_id_probe",
    "eval_run",
    "fit_tau_crossfit",
    "macro_f1",
    "noninferiority_readout",
    "rankme",
    "run_from_npz",
    "superiority_readout",
    "theta_eff_from_aa",
    "write_bundle",
]
