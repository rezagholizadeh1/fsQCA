"""Truth-table construction and sufficiency measures."""

from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
import pandas as pd


def row_membership(df: pd.DataFrame, conditions: Sequence[str], bits: Sequence[int]) -> np.ndarray:
    """Membership of every case in one truth-table row (a full conjunction)."""
    cols = [df[c].to_numpy(float) if b == 1 else 1.0 - df[c].to_numpy(float) for c, b in zip(conditions, bits)]
    return np.minimum.reduce(cols)


def build_truth_table(
    df: pd.DataFrame,
    conditions: Sequence[str],
    outcome: str,
    n_cut: int = 1,
    incl_cut: float = 0.80,
    pri_cut: float | None = None,
    negate_outcome: bool = False,
) -> pd.DataFrame:
    """Build the 2^k truth table for a set of calibrated conditions.

    Each case is assigned to the single row in which its membership exceeds 0.5
    (a case can exceed 0.5 in at most one row). For every row:

    * ``n``    number of such cases
    * ``incl`` consistency of sufficiency: sum(min(m, y)) / sum(m), over *all* cases
    * ``PRI``  proportional reduction in inconsistency
    * ``out``  1 if n >= n_cut and incl >= incl_cut (and PRI >= pri_cut), 0 if the row
               is populated but inconsistent, <NA> for logical remainders

    Rows with fewer than ``n_cut`` cases are treated as remainders.
    """
    y = df[outcome].to_numpy(float)
    if negate_outcome:
        y = 1.0 - y
    records = []
    for bits in product((1, 0), repeat=len(conditions)):
        m = row_membership(df, conditions, bits)
        members = np.where(m > 0.5)[0]
        n = len(members)
        inter = np.minimum(m, y)
        denom = m.sum()
        incl = inter.sum() / denom if denom > 0 else np.nan
        inter_not = np.minimum(inter, 1.0 - y)
        pri_den = denom - inter_not.sum()
        pri = (inter.sum() - inter_not.sum()) / pri_den if pri_den > 0 else np.nan

        if n < n_cut:
            out = pd.NA
        else:
            ok = incl >= incl_cut and (pri_cut is None or (not np.isnan(pri) and pri >= pri_cut))
            out = 1 if ok else 0
        records.append({**dict(zip(conditions, bits)), "n": n, "incl": incl, "PRI": pri, "out": out, "cases": list(df.index[members])})
    tt = pd.DataFrame(records)
    tt["out"] = tt["out"].astype("Int64")
    return tt


def suggest_incl_cut(truth_table: pd.DataFrame, floor: float = 0.75) -> float:
    """Consistency threshold at the largest gap between sorted row consistencies.

    Standard QCA practice is to place the cut-off at a natural break in the sorted
    consistency scores of populated rows (and never below ~0.75). The returned value
    is the midpoint of the largest gap among rows scoring at least ``floor``.
    """
    scores = np.sort(truth_table.loc[truth_table["out"].notna(), "incl"].dropna().to_numpy())[::-1]
    scores = scores[scores >= floor]
    if len(scores) < 2:
        return float(floor)
    gaps = scores[:-1] - scores[1:]
    k = int(np.argmax(gaps))
    return float((scores[k] + scores[k + 1]) / 2)
