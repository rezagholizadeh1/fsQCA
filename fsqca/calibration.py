"""Direct calibration of raw scores into fuzzy-set membership (Ragin, 2008).

The direct method maps a raw score onto log odds of membership, anchored at
three qualitative thresholds:

* full non-membership  -> log odds of -``log_odds`` (membership ~ 0.05 for 3.0)
* crossover            -> log odds of 0             (membership  = 0.50)
* full membership      -> log odds of +``log_odds`` (membership ~ 0.95 for 3.0)

Deviations are scaled separately below and above the crossover, so the
transformation can be asymmetric.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_QUANTILES = (0.05, 0.50, 0.95)


def calibrate(x, full_out: float, crossover: float, full_in: float, log_odds: float = 3.0) -> np.ndarray:
    """Calibrate raw scores with the direct method."""
    if not (full_out < crossover < full_in):
        raise ValueError("Anchors must satisfy full_out < crossover < full_in.")
    x = np.asarray(x, float)
    dev = x - crossover
    scale = np.where(dev >= 0, log_odds / (full_in - crossover), log_odds / (crossover - full_out))
    return 1.0 / (1.0 + np.exp(-dev * scale))


def quantile_anchors(x, quantiles: Sequence[float] = DEFAULT_QUANTILES) -> tuple[float, float, float]:
    """Data-driven anchors: (full_out, crossover, full_in) at the given quantiles."""
    lo, mid, hi = np.quantile(np.asarray(x, float), quantiles)
    return float(lo), float(mid), float(hi)


def calibrate_frame(
    df: pd.DataFrame,
    columns: Sequence[str],
    anchors: Mapping[str, tuple[float, float, float]] | None = None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    log_odds: float = 3.0,
    avoid_exact_half: float = 0.001,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float, float]]]:
    """Calibrate several columns at once.

    Anchors default to sample quantiles; pass ``anchors`` to fix them (for
    example to reuse the full-sample anchors on a resampled data set).
    Memberships of exactly 0.5 are shifted by ``avoid_exact_half`` because such
    cases cannot be assigned to either side of the crossover.
    """
    out = df.copy()
    used: dict[str, tuple[float, float, float]] = {}
    for col in columns:
        a = anchors[col] if anchors is not None and col in anchors else quantile_anchors(df[col], quantiles)
        m = calibrate(df[col], *a, log_odds=log_odds)
        if avoid_exact_half:
            m = np.where(np.isclose(m, 0.5), 0.5 + avoid_exact_half, m)
        out[col] = m
        used[col] = a
    return out, used
