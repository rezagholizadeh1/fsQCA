"""Fuzzy-set operators and literal/term helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def negate(x):
    """Fuzzy negation: 1 - membership."""
    return 1.0 - np.asarray(x, float)


def f_and(*arrays):
    """Fuzzy intersection (element-wise minimum)."""
    return np.minimum.reduce([np.asarray(a, float) for a in arrays])


def f_or(*arrays):
    """Fuzzy union (element-wise maximum)."""
    return np.maximum.reduce([np.asarray(a, float) for a in arrays])


@dataclass(frozen=True)
class Term:
    """A conjunction of condition literals, e.g. people * ~culture.

    ``literals`` is a tuple of ``(condition, present)`` pairs where
    ``present`` is 1 (condition present) or 0 (condition absent / negated).
    """

    literals: tuple[tuple[str, int], ...]

    @property
    def label(self) -> str:
        return "*".join(c if p == 1 else f"~{c}" for c, p in self.literals) or "(all cases)"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.label

    def membership(self, df: pd.DataFrame) -> np.ndarray:
        """Fuzzy membership of every case in this term (minimum over literals)."""
        if not self.literals:
            return np.ones(len(df))
        cols = [df[c].to_numpy(float) if p == 1 else 1.0 - df[c].to_numpy(float) for c, p in self.literals]
        return f_and(*cols)

    def covers_row(self, bits: Sequence[int], conditions: Sequence[str]) -> bool:
        """Does this term cover a Boolean truth-table row (tuple of 0/1)?"""
        index = {c: i for i, c in enumerate(conditions)}
        return all(bits[index[c]] == p for c, p in self.literals)


def term_from_implicant(implicant: Iterable[int], conditions: Sequence[str]) -> Term:
    """Build a Term from a QM implicant where -1 means 'condition eliminated'."""
    return Term(tuple((c, int(v)) for c, v in zip(conditions, implicant) if v != -1))
