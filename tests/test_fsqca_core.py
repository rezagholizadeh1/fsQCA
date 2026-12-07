import itertools

import numpy as np
import pandas as pd
import pytest

from fsqca import (
    Term,
    analyze_sufficiency,
    build_truth_table,
    calibrate,
    minimize,
    necessity_table,
    solution_metrics,
)
from fsqca.minimize import _covers, prime_implicants


# ------------------------------------------------------------- calibration
def test_calibration_anchor_values():
    m = calibrate([1, 4, 7], 1, 4, 7)
    assert m[1] == pytest.approx(0.5)
    assert m[0] == pytest.approx(1 / (1 + np.exp(3)), abs=1e-9)
    assert m[2] == pytest.approx(1 / (1 + np.exp(-3)), abs=1e-9)


def test_calibration_is_monotone_and_bounded():
    x = np.linspace(0, 10, 200)
    m = calibrate(x, 2, 5, 9)
    assert np.all(np.diff(m) > 0) and m.min() > 0 and m.max() < 1


def test_calibration_rejects_bad_anchors():
    with pytest.raises(ValueError):
        calibrate([1, 2, 3], 3, 2, 1)


# --------------------------------------------------------------- necessity
def test_necessity_hand_example():
    df = pd.DataFrame({"x": [0.9, 0.8, 0.2], "y": [0.7, 0.6, 0.1]})
    t = necessity_table(df, ["x"], "y", include_negations=False)
    inter = np.minimum(df.x, df.y).sum()  # 0.7 + 0.6 + 0.1 = 1.4
    assert t.loc["x", "consistency"] == pytest.approx(inter / df.y.sum())
    assert t.loc["x", "coverage"] == pytest.approx(inter / df.x.sum())


# ------------------------------------------------------------- truth table
def _crisp(rows):
    return pd.DataFrame(rows, columns=["A", "B", "Y"]).astype(float)


def test_truth_table_consistency_crisp():
    df = _crisp([(1, 1, 1)] * 3 + [(1, 0, 1)] * 2 + [(1, 0, 0)] * 2 + [(0, 0, 0)] * 2)
    tt = build_truth_table(df, ["A", "B"], "Y", n_cut=1, incl_cut=0.8).set_index(["A", "B"])
    assert tt.loc[(1, 1), "incl"] == pytest.approx(1.0)
    assert tt.loc[(1, 0), "incl"] == pytest.approx(2 / 4)
    assert tt.loc[(1, 1), "out"] == 1 and tt.loc[(1, 0), "out"] == 0
    assert pd.isna(tt.loc[(0, 1), "out"]) and tt.loc[(0, 1), "n"] == 0


def test_solution_types_differ_as_theory_says():
    # (A=1,B=0) is sufficient; (A=1,B=1) was never observed
    df = _crisp([(1, 0, 1)] * 3 + [(0, 0, 0)] * 2 + [(0, 1, 0)] * 2)
    cons = analyze_sufficiency(df, ["A", "B"], "Y", solution="conservative")
    pars = analyze_sufficiency(df, ["A", "B"], "Y", solution="parsimonious")
    inter = analyze_sufficiency(df, ["A", "B"], "Y", solution="intermediate")
    assert cons.term_labels == ["A*~B"]
    assert pars.term_labels == ["A"]
    # (1,1) is an easy counterfactual (B switched ON), so the intermediate solution uses it
    assert inter.term_labels == ["A"]


def test_intermediate_rejects_difficult_counterfactual():
    # (A=1,B=1) sufficient; (A=0,B=1) unobserved. Reaching it needs *removing* a contributor.
    df = _crisp([(1, 1, 1)] * 3 + [(1, 0, 0)] * 2 + [(0, 0, 0)] * 2)
    pars = analyze_sufficiency(df, ["A", "B"], "Y", solution="parsimonious")
    inter = analyze_sufficiency(df, ["A", "B"], "Y", solution="intermediate")
    assert pars.term_labels == ["B"]
    assert inter.term_labels == ["A*B"]


# ----------------------------------------------- QM: property-based checks
def _all_implicants(k):
    return list(itertools.product((1, 0, -1), repeat=k))


def _brute_min_cover_size(required, allowed, k):
    valid = [i for i in _all_implicants(k) if all(m in allowed for m in itertools.product((0, 1), repeat=k) if _covers(i, m))]
    for size in range(1, len(valid) + 1):
        for combo in itertools.combinations(valid, size):
            if all(any(_covers(i, m) for i in combo) for m in required):
                return size
    return 0


@pytest.mark.parametrize("seed", range(12))
def test_qm_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    k = 4
    conds = list("ABCD")
    rows = list(itertools.product((1, 0), repeat=k))
    codes = rng.choice([1, 0, None], size=len(rows), p=[0.3, 0.45, 0.25])
    tt = pd.DataFrame(rows, columns=conds)
    tt["out"] = pd.array([c if c is not None else pd.NA for c in codes], dtype="Int64")
    required = {r for r, c in zip(rows, codes) if c == 1}
    zeros = {r for r, c in zip(rows, codes) if c == 0}
    if not required:
        assert minimize(tt, conds, "parsimonious") == []
        return
    models = minimize(tt, conds, "parsimonious")
    allowed = set(rows) - zeros
    # every model: covers all required rows, never covers a contradictory (0) row
    for model in models:
        for r in required:
            assert any(t.covers_row(r, conds) for t in model)
        for z in zeros:
            assert not any(t.covers_row(z, conds) for t in model)
    assert len(models[0]) == _brute_min_cover_size(required, allowed, k)
    # conservative solution never uses remainders
    cons = minimize(tt, conds, "conservative")
    remainder = {r for r, c in zip(rows, codes) if c is None}
    for model in cons:
        for t in model:
            assert not any(t.covers_row(r, conds) for r in remainder)


def test_prime_implicants_textbook_example():
    # f(A,B,C,D) = sum m(4,8,10,11,12,15) + d(9,14)  (classic QM example)
    def bits(n):
        return tuple(int(b) for b in format(n, "04b"))

    mins = {bits(n) for n in (4, 8, 10, 11, 12, 15, 9, 14)}
    primes = prime_implicants(mins)
    expected = {
        (-1, 1, 0, 0),   # B ~C ~D
        (1, 0, -1, -1),  # A ~B
        (1, -1, 1, -1),  # A C
        (1, -1, -1, 0),  # A ~D
    }
    assert primes == expected


# -------------------------------------------------------- solution metrics
def test_solution_metrics_unique_coverage():
    df = pd.DataFrame(
        {
            "a": [1.0, 1.0, 0.0, 0.0],
            "b": [0.0, 1.0, 1.0, 0.0],
            "y": [1.0, 1.0, 1.0, 0.0],
        }
    )
    table, overall = solution_metrics(df, [Term((("a", 1),)), Term((("b", 1),))], "y")
    assert table.loc["a", "consistency"] == 1.0
    assert table.loc["a", "raw_coverage"] == pytest.approx(2 / 3)
    assert table.loc["a", "unique_coverage"] == pytest.approx(1 / 3)
    assert overall["solution_coverage"] == pytest.approx(1.0)
