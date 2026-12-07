import numpy as np
import pandas as pd
import pytest

from fsqca.simulate import simulate_firms
from surfaces import InteractionModel, LocalLinear, cv_model_comparison, nested_f_test
from surfaces.interaction import design, term_names


def test_local_linear_is_exact_for_linear_functions():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = 1 + 2 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2]
    ll = LocalLinear(bandwidth=0.8).fit(X, y)
    Q = rng.normal(size=(15, 3)) * 0.5
    np.testing.assert_allclose(ll.predict(Q).estimate, 1 + 2 * Q[:, 0] - Q[:, 1] + 0.5 * Q[:, 2], atol=1e-6)


def test_loo_shortcut_matches_brute_force_refit():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2))
    y = np.sin(X[:, 0]) + 0.3 * rng.normal(size=40)
    h = 0.9
    ll = LocalLinear(bandwidth=h).fit(X, y)
    shortcut = ll._loo_cv(h)
    errs = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        # refit on the other points, standardising with the *full-sample* moments as the shortcut does
        m = LocalLinear(bandwidth=h)
        m.mean_, m.sd_ = ll.mean_, ll.sd_
        m.Z_, m.y_ = ll.Z_[keep], y[keep]
        L, _ = m._smoother(ll.Z_[i:i + 1], h)
        errs.append((y[i] - (L @ y[keep])[0]) ** 2)
    assert shortcut == pytest.approx(np.mean(errs), rel=1e-6)


def test_effective_sample_size_bounds_and_shrinks_with_bandwidth():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 3))
    y = rng.normal(size=100)
    q = np.zeros((1, 3))
    small = LocalLinear(bandwidth=0.3).fit(X, y).predict(q).n_eff[0]
    big = LocalLinear(bandwidth=2.0).fit(X, y).predict(q).n_eff[0]
    assert 1 <= small < big <= 100


def test_standard_error_is_roughly_calibrated():
    # coverage of the pointwise band for a smooth truth should be near nominal
    rng = np.random.default_rng(4)
    q = np.zeros((1, 2))
    hits, reps = 0, 150
    for _ in range(reps):
        X = rng.normal(size=(150, 2))
        y = 0.5 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 1, 150)
        p = LocalLinear(bandwidth=1.0).fit(X, y).predict(q)
        lo, hi = p.band()
        hits += lo[0] <= 0 <= hi[0]
    assert 0.88 <= hits / reps <= 0.99


def test_design_matrix_and_names_agree():
    Z = np.random.default_rng(0).normal(size=(10, 3))
    assert design(Z, 3).shape[1] == len(term_names(list("abc"), 3)) == 8


def test_three_way_interaction_recovered_from_simulated_truth():
    rng = np.random.default_rng(5)
    n = 4000
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    df["y"] = 1 + 0.5 * df.a + 0.3 * df.b + 0.8 * df.a * df.b * df.c + rng.normal(0, 1, n)
    m = InteractionModel(list("abc"), "y", 3).fit(df)
    t = m.coef_table()
    assert t.loc["a:b:c", "ci_low"] < 0.8 < t.loc["a:b:c", "ci_high"]
    f, p, k = nested_f_test(InteractionModel(list("abc"), "y", 2).fit(df), m)
    assert p < 1e-6 and k == 1


def test_cv_prefers_flexible_models_on_nonlinear_truth():
    df = simulate_firms()
    cv = cv_model_comparison(df, ["people", "process", "technology"], "capability", n_repeats=3)
    assert cv.loc["Main effects only", "rmse_mean"] > cv.loc["Local-linear smoother", "rmse_mean"]
