"""Boolean minimisation (Quine-McCluskey) of truth-table rows into solution terms.

Three solution types are supported, differing only in how *logical remainders*
(unobserved configurations) are treated:

* ``conservative``  : no remainders are used (complex solution)
* ``parsimonious``  : all remainders are used as simplifying assumptions
* ``intermediate``  : only *easy counterfactuals* are used, i.e. remainders that differ from
                      a sufficient row only by switching on conditions expected, on
                      theoretical grounds, to contribute to the outcome (Ragin & Sonnett, 2005)

Implicants are tuples over the conditions with values 1 (present), 0 (absent)
and -1 (condition eliminated).
"""

from __future__ import annotations

from itertools import combinations
from typing import Mapping, Sequence

import pandas as pd

from .sets import Term, term_from_implicant

Implicant = tuple[int, ...]


# ------------------------------------------------------------------ QM core
def _combine(a: Implicant, b: Implicant) -> Implicant | None:
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(diff) == 1 and a[diff[0]] != -1 and b[diff[0]] != -1:
        merged = list(a)
        merged[diff[0]] = -1
        return tuple(merged)
    return None


def prime_implicants(minterms: set[Implicant]) -> set[Implicant]:
    """All prime implicants of a set of minterms (required rows plus don't-cares)."""
    current = set(minterms)
    primes: set[Implicant] = set()
    while current:
        merged: set[Implicant] = set()
        used: set[Implicant] = set()
        ordered = sorted(current)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                c = _combine(a, b)
                if c is not None:
                    merged.add(c)
                    used.add(a)
                    used.add(b)
        primes |= current - used
        current = merged
    return primes


def _covers(implicant: Implicant, minterm: Implicant) -> bool:
    return all(i == -1 or i == m for i, m in zip(implicant, minterm))


def minimal_covers(primes: set[Implicant], required: set[Implicant]) -> list[tuple[Implicant, ...]]:
    """All minimum-cardinality sets of prime implicants that cover every required minterm."""
    if not required:
        return []
    cover = {p: {m for m in required if _covers(p, m)} for p in primes}
    cover = {p: c for p, c in cover.items() if c}

    essential: set[Implicant] = set()
    for m in required:
        holders = [p for p, c in cover.items() if m in c]
        if len(holders) == 1:
            essential.add(holders[0])
    remaining = set(required)
    for p in essential:
        remaining -= cover[p]
    if not remaining:
        return [tuple(sorted(essential))]

    pool = sorted(p for p in cover if p not in essential and cover[p] & remaining)
    for k in range(1, len(pool) + 1):
        found = [
            tuple(sorted(essential | set(combo)))
            for combo in combinations(pool, k)
            if set().union(*(cover[p] for p in combo)) >= remaining
        ]
        if found:
            return found
    return []  # pragma: no cover - cannot happen: primes always cover the required set


# ---------------------------------------------------------- remainder logic
def _bits(row: pd.Series, conditions: Sequence[str]) -> Implicant:
    return tuple(int(row[c]) for c in conditions)


def easy_counterfactuals(
    remainders: set[Implicant],
    required: set[Implicant],
    directional: Mapping[str, int | None],
    conditions: Sequence[str],
) -> set[Implicant]:
    """Remainders reachable from a sufficient row by switching *on* expected contributors only."""
    expected = [directional.get(c) for c in conditions]
    easy = set()
    for r in remainders:
        for s in required:
            if all(rv == sv or (e is not None and rv == e and sv != e) for rv, sv, e in zip(r, s, expected)):
                easy.add(r)
                break
    return easy


# ------------------------------------------------------------------- public
def minimize(
    truth_table: pd.DataFrame,
    conditions: Sequence[str],
    solution: str = "intermediate",
    directional: Mapping[str, int | None] | None = None,
) -> list[list[Term]]:
    """Minimise a truth table; returns every minimal model (a list of Terms each).

    ``directional`` maps each condition to 1 (its presence is expected to contribute to the
    outcome), 0 (its absence is expected to contribute) or None (no expectation). It is only
    used for the intermediate solution and defaults to 1 for every condition.
    """
    if solution not in {"conservative", "parsimonious", "intermediate"}:
        raise ValueError("solution must be 'conservative', 'parsimonious' or 'intermediate'")
    required = {_bits(r, conditions) for _, r in truth_table[truth_table["out"] == 1].iterrows()}
    remainders = {_bits(r, conditions) for _, r in truth_table[truth_table["out"].isna()].iterrows()}

    if solution == "conservative":
        dont_care: set[Implicant] = set()
    elif solution == "parsimonious":
        dont_care = remainders
    else:
        directional = directional or {c: 1 for c in conditions}
        dont_care = easy_counterfactuals(remainders, required, directional, conditions)

    primes = prime_implicants(required | dont_care)
    models = minimal_covers(primes, required)
    out = [[term_from_implicant(p, conditions) for p in model] for model in models]
    # most parsimonious model first: fewer literals overall, then alphabetical
    out.sort(key=lambda m: (sum(len(t.literals) for t in m), [t.label for t in m]))
    return out
