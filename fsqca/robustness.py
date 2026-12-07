"""Robustness checks for QCA solutions.

QCA results depend on researcher choices (calibration anchors, frequency and consistency
thresholds) and on the particular cases in the sample. This module re-runs the analysis
under systematic variations and reports how often each solution term survives.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .calibration import calibrate_frame
from .sufficiency import analyze_sufficiency


def _signature(terms: Sequence[str]) -> str:
    return " + ".join(sorted(terms)) if terms else "(no solution)"


def drop_rows_resampling(
    calibrated: pd.DataFrame,
    conditions: Sequence[str],
    outcome: str,
    n_drop: int,
    n_runs: int = 200,
    seed: int = 42,
    **qca_kwargs,
) -> pd.DataFrame:
    """Repeatedly delete ``n_drop`` random cases and re-run the sufficiency analysis.

    Calibration anchors stay fixed (they are properties of the full sample, not of a
    resample); pass the same QCA settings you used for the main analysis.
    """
    rng = np.random.default_rng(seed)
    records = []
    for run in range(n_runs):
        keep = np.sort(rng.choice(len(calibrated), size=len(calibrated) - n_drop, replace=False))
        res = analyze_sufficiency(calibrated.iloc[keep], conditions, outcome, **qca_kwargs)
        records.append(
            dict(run=run, terms=res.term_labels, signature=_signature(res.term_labels),
                 consistency=res.solution_consistency, coverage=res.solution_coverage)
        )
    return pd.DataFrame(records)


def term_stability(runs: pd.DataFrame, reference_terms: Sequence[str]) -> pd.DataFrame:
    """Share of resampling runs in which each reference term re-appears (and the exact solution)."""
    n = len(runs)
    rows = [
        {"item": t, "share_of_runs": float(np.mean([t in terms for terms in runs["terms"]]))}
        for t in reference_terms
    ]
    rows.append({"item": "exact same solution", "share_of_runs": float((runs["signature"] == _signature(reference_terms)).mean())})
    out = pd.DataFrame(rows).set_index("item")
    out["n_runs"] = n
    return out


def threshold_grid(
    calibrated: pd.DataFrame,
    conditions: Sequence[str],
    outcome: str,
    incl_cuts: Sequence[float],
    n_cuts: Sequence[int],
    **qca_kwargs,
) -> pd.DataFrame:
    """Solutions across a grid of consistency and frequency thresholds."""
    rows = []
    for n_cut in n_cuts:
        for incl in incl_cuts:
            res = analyze_sufficiency(calibrated, conditions, outcome, n_cut=n_cut, incl_cut=incl, **qca_kwargs)
            rows.append(
                dict(n_cut=n_cut, incl_cut=incl, solution=_signature(res.term_labels),
                     consistency=res.solution_consistency, coverage=res.solution_coverage)
            )
    return pd.DataFrame(rows)


def anchor_sensitivity(
    raw: pd.DataFrame,
    columns: Sequence[str],
    conditions: Sequence[str],
    outcome: str,
    quantile_sets: Mapping[str, Sequence[float]],
    **qca_kwargs,
) -> pd.DataFrame:
    """Solutions when calibration anchors are placed at different sample quantiles."""
    rows = []
    for label, q in quantile_sets.items():
        cal, _ = calibrate_frame(raw, columns, quantiles=q)
        res = analyze_sufficiency(cal, conditions, outcome, **qca_kwargs)
        rows.append(
            dict(anchors=label, solution=_signature(res.term_labels), consistency=res.solution_consistency,
                 coverage=res.solution_coverage)
        )
    return pd.DataFrame(rows)
