"""Sufficiency analysis: from calibrated data to solution terms and fit measures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .minimize import minimize
from .sets import Term
from .truth_table import build_truth_table


def solution_metrics(
    df: pd.DataFrame, terms: Sequence[Term], outcome: str, negate_outcome: bool = False
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Consistency and coverage for each term and for the whole solution.

    * consistency          = sum(min(t, y)) / sum(t)
    * raw coverage         = sum(min(t, y)) / sum(y)
    * unique coverage      = share of the outcome covered by this term and no other term
    * solution consistency / coverage use the union (maximum) of all terms
    """
    y = df[outcome].to_numpy(float)
    if negate_outcome:
        y = 1.0 - y
    memberships = np.vstack([t.membership(df) for t in terms])
    union = memberships.max(axis=0)
    rows = []
    for k, t in enumerate(terms):
        m = memberships[k]
        others = np.delete(memberships, k, axis=0)
        others_union = others.max(axis=0) if len(others) else np.zeros_like(y)
        rows.append(
            {
                "term": t.label,
                "consistency": np.minimum(m, y).sum() / m.sum(),
                "raw_coverage": np.minimum(m, y).sum() / y.sum(),
                "unique_coverage": (np.minimum(y, union).sum() - np.minimum(y, others_union).sum()) / y.sum(),
                "n_members": int((m > 0.5).sum()),
            }
        )
    overall = {
        "solution_consistency": float(np.minimum(union, y).sum() / union.sum()),
        "solution_coverage": float(np.minimum(union, y).sum() / y.sum()),
    }
    return pd.DataFrame(rows).set_index("term"), overall


@dataclass
class SufficiencyResult:
    truth_table: pd.DataFrame
    models: list[list[Term]]
    best: list[Term]
    terms: pd.DataFrame
    solution_consistency: float
    solution_coverage: float
    params: dict = field(default_factory=dict)

    @property
    def term_labels(self) -> list[str]:
        return [t.label for t in self.best]


def analyze_sufficiency(
    calibrated: pd.DataFrame,
    conditions: Sequence[str],
    outcome: str,
    n_cut: int = 1,
    incl_cut: float = 0.80,
    pri_cut: float | None = None,
    solution: str = "intermediate",
    directional: Mapping[str, int | None] | None = None,
    negate_outcome: bool = False,
) -> SufficiencyResult:
    """Truth table -> Boolean minimisation -> fit measures, in one call."""
    tt = build_truth_table(calibrated, conditions, outcome, n_cut, incl_cut, pri_cut, negate_outcome)
    models = minimize(tt, conditions, solution, directional)
    params = dict(n_cut=n_cut, incl_cut=incl_cut, pri_cut=pri_cut, solution=solution, negate_outcome=negate_outcome)
    if not models:
        return SufficiencyResult(tt, [], [], pd.DataFrame(), np.nan, np.nan, params)

    # among equally minimal models, report the one with the highest solution coverage
    scored = []
    for m in models:
        table, overall = solution_metrics(calibrated, m, outcome, negate_outcome)
        scored.append((overall["solution_coverage"], m, table, overall))
    scored.sort(key=lambda s: -s[0])
    _, best, table, overall = scored[0]
    return SufficiencyResult(tt, models, best, table, overall["solution_consistency"], overall["solution_coverage"], params)
