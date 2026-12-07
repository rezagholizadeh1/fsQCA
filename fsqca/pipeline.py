"""One-call convenience pipeline: raw scores -> calibration -> truth table -> solution."""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from .calibration import DEFAULT_QUANTILES, calibrate_frame
from .sufficiency import SufficiencyResult, analyze_sufficiency
from .truth_table import build_truth_table, suggest_incl_cut


def run_pipeline(
    raw: pd.DataFrame,
    conditions: Sequence[str],
    outcome: str,
    n_cut: int = 3,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    incl_cut: float | None = None,
    solution: str = "intermediate",
    negate_outcome: bool = False,
    directional: Mapping[str, int | None] | None = None,
) -> tuple[pd.DataFrame, dict, SufficiencyResult]:
    """Calibrate, choose the consistency cut-off at a natural break (unless given), and solve.

    Returns ``(calibrated_frame, anchors, result)``.
    """
    cal, anchors = calibrate_frame(raw, list(conditions) + [outcome], quantiles=quantiles)
    if incl_cut is None:
        probe = build_truth_table(cal, conditions, outcome, n_cut=n_cut, incl_cut=0.8, negate_outcome=negate_outcome)
        incl_cut = suggest_incl_cut(probe)
    res = analyze_sufficiency(cal, conditions, outcome, n_cut=n_cut, incl_cut=incl_cut, solution=solution,
                              negate_outcome=negate_outcome, directional=directional)
    res.params["incl_cut"] = incl_cut
    return cal, anchors, res
