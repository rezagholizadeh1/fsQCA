import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from fsqca import analyze_sufficiency, build_truth_table, calibrate_frame, suggest_incl_cut
from fsqca.profile import (
    benjamini_hochberg,
    cohens_d,
    cohens_h,
    composition_permutation_test,
    median_mad_profile,
    members_of,
    profile_configuration,
    welch_mean_diff_ci,
)
from fsqca.robustness import drop_rows_resampling, term_stability
from fsqca.simulate import DRIVERS, TRUE_CONFIGURATIONS, simulate_firms


@pytest.fixture(scope="module")
def setup():
    df = simulate_firms()
    cal, _ = calibrate_frame(df, DRIVERS + ["capability"])
    cut = suggest_incl_cut(build_truth_table(cal, DRIVERS, "capability", n_cut=3))
    res = analyze_sufficiency(cal, DRIVERS, "capability", n_cut=3, incl_cut=cut)
    return df, cal, cut, res


# ------------------------------------------------------------- simulation
def test_shipped_sample_recovers_planted_configurations(setup):
    _, _, _, res = setup
    assert sorted(res.term_labels) == sorted(TRUE_CONFIGURATIONS)
    assert res.solution_consistency > 0.9


def test_simulation_is_reproducible():
    pd.testing.assert_frame_equal(simulate_firms(seed=3), simulate_firms(seed=3))


# --------------------------------------------------------------- profiling
def test_benjamini_hochberg_matches_statsmodels():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    ref = multipletests(p, method="fdr_bh")[1]
    np.testing.assert_allclose(benjamini_hochberg(p), ref)


def test_effect_sizes_known_values():
    assert cohens_h(0.5, 0.5) == 0
    assert cohens_h(0.9, 0.1) == pytest.approx(2 * np.arcsin(np.sqrt(0.9)) - 2 * np.arcsin(np.sqrt(0.1)))
    a, b = np.array([1.0, 2, 3, 4, 5]), np.array([3.0, 4, 5, 6, 7])
    assert cohens_d(a, b) == pytest.approx(-2 / np.sqrt(2.5))
    diff, lo, hi = welch_mean_diff_ci(a, b)
    assert diff == -2 and lo < diff < hi


def test_profile_finds_planted_age_effect(setup):
    df, cal, _, res = setup
    term = next(t for t in res.best if t.label == "process*technology*culture")
    prof = profile_configuration(df, members_of(cal, term), ["firm_age"], [], {"firm_age": np.log}).iloc[0]
    assert prof["effect"] < -0.4 and prof["q"] < 0.05


def test_composition_test_detects_difference_and_null():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"ind": rng.choice(list("abc"), 300)})
    m_null = pd.Series(rng.random(300) < 0.4)
    assert composition_permutation_test(d, m_null, "ind", 500)[1] > 0.05
    m_alt = pd.Series((d["ind"] == "a").to_numpy() & (rng.random(300) < 0.9))
    assert composition_permutation_test(d, m_alt, "ind", 500)[1] < 0.01


def test_median_mad_profile_shape(setup):
    _, cal, _, res = setup
    prof = median_mad_profile(cal, members_of(cal, res.best[0]), DRIVERS)
    assert list(prof.columns) == ["median", "mad_scaled"] and len(prof) == 4
    assert (prof["median"].between(0, 1)).all()


# -------------------------------------------------------------- robustness
def test_resampling_is_reproducible_and_stable(setup):
    _, cal, cut, res = setup
    kw = dict(n_cut=3, incl_cut=cut)
    r1 = drop_rows_resampling(cal, DRIVERS, "capability", n_drop=15, n_runs=40, seed=5, **kw)
    r2 = drop_rows_resampling(cal, DRIVERS, "capability", n_drop=15, n_runs=40, seed=5, **kw)
    pd.testing.assert_frame_equal(r1, r2)
    stab = term_stability(r1, res.term_labels)
    assert stab.loc["people*process", "share_of_runs"] > 0.9
