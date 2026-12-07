"""Analysis of necessary conditions."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def necessity_table(
    df: pd.DataFrame,
    conditions: Sequence[str],
    outcome: str,
    negate_outcome: bool = False,
    include_negations: bool = True,
) -> pd.DataFrame:
    """Consistency, coverage and relevance of necessity (RoN) for each condition.

    * consistency = sum(min(x, y)) / sum(y)        (is X a superset of Y?)
    * coverage    = sum(min(x, y)) / sum(x)
    * RoN         = sum(1 - x) / sum(1 - min(x, y)) (Schneider & Wagemann, 2012);
      low RoN flags *trivial* necessity, i.e. a condition that is almost always present.
    """
    y = df[outcome].to_numpy(float)
    if negate_outcome:
        y = 1.0 - y
    rows = []
    for c in conditions:
        x0 = df[c].to_numpy(float)
        variants = [(c, x0)]
        if include_negations:
            variants.append((f"~{c}", 1.0 - x0))
        for name, x in variants:
            inter = np.minimum(x, y)
            rows.append(
                {
                    "condition": name,
                    "consistency": inter.sum() / y.sum(),
                    "coverage": inter.sum() / x.sum(),
                    "RoN": (1.0 - x).sum() / (1.0 - inter).sum(),
                }
            )
    return pd.DataFrame(rows).set_index("condition")
