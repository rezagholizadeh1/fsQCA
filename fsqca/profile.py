"""Profiling the firms that belong to a configuration.

After a solution term is found, a natural follow-up question is *which kinds of firms*
follow it. This module compares the member firms (membership > 0.5 in the term) against all
remaining firms on observed characteristics, reporting for each comparison

* the raw difference with a 95% confidence interval,
* a standardised effect size (Cohen's d for continuous, Cohen's h for proportions),
* a p-value (Welch t-test; Fisher's exact test), and
* a Benjamini-Hochberg false-discovery-rate adjusted q-value across *all* comparisons.

The q-value matters: profiling runs many tests per configuration, and unadjusted p-values
overstate the evidence. Results are exploratory, not confirmatory.
"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .sets import Term


# ---------------------------------------------------------------- helpers
def members_of(calibrated: pd.DataFrame, term: Term, threshold: float = 0.5) -> pd.Series:
    """Boolean mask: cases whose membership in ``term`` exceeds ``threshold``."""
    return pd.Series(term.membership(calibrated) > threshold, index=calibrated.index, name=term.label)


def benjamini_hochberg(p: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaNs are passed through."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference with pooled standard deviation."""
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def cohens_d_ci(d: float, n1: int, n2: int, z: float = 1.96) -> tuple[float, float]:
    se = np.sqrt((n1 + n2) / (n1 * n2) + d**2 / (2 * (n1 + n2)))
    return d - z * se, d + z * se


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for a difference between two proportions (arcsine transform)."""
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def cohens_h_ci(h: float, n1: int, n2: int, z: float = 1.96) -> tuple[float, float]:
    se = np.sqrt(1 / n1 + 1 / n2)
    return h - z * se, h + z * se


def welch_mean_diff_ci(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean difference with a Welch-Satterthwaite confidence interval."""
    v1, v2 = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1**2 / (len(a) - 1) + v2**2 / (len(b) - 1))
    t = stats.t.ppf(1 - (1 - level) / 2, df)
    diff = a.mean() - b.mean()
    return float(diff), float(diff - t * se), float(diff + t * se)


# ---------------------------------------------------------------- profiling
def profile_configuration(
    data: pd.DataFrame,
    members: pd.Series,
    continuous: Sequence[str] = (),
    categorical: Sequence[str] = (),
    transforms: Mapping[str, Callable] | None = None,
) -> pd.DataFrame:
    """Compare member firms with all other firms on observed characteristics.

    ``transforms`` maps a continuous column to a function applied before testing (e.g.
    ``np.log`` for right-skewed counts); the row label then reads ``log(column)``.
    Categorical columns are expanded into one row per level (share of firms in that level).
    """
    transforms = transforms or {}
    g = data.loc[members]
    r = data.loc[~members]
    n1, n2 = len(g), len(r)
    rows = []

    for col in continuous:
        f = transforms.get(col, lambda x: x)
        label = f"{f.__name__}({col})" if col in transforms else col
        a, b = f(g[col].to_numpy(float)), f(r[col].to_numpy(float))
        diff, lo, hi = welch_mean_diff_ci(a, b)
        d = cohens_d(a, b)
        d_lo, d_hi = cohens_d_ci(d, n1, n2)
        rows.append(
            dict(variable=label, kind="continuous", group_value=a.mean(), rest_value=b.mean(), diff=diff, diff_ci_low=lo,
                 diff_ci_high=hi, effect=d, effect_ci_low=d_lo, effect_ci_high=d_hi, effect_type="d",
                 p=stats.ttest_ind(a, b, equal_var=False).pvalue)
        )

    for col in categorical:
        for level in sorted(data[col].dropna().unique()):
            k1, k2 = int((g[col] == level).sum()), int((r[col] == level).sum())
            p1, p2 = k1 / n1, k2 / n2
            se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
            h = cohens_h(p1, p2)
            h_lo, h_hi = cohens_h_ci(h, n1, n2)
            rows.append(
                dict(variable=f"{col} = {level}", kind="share", group_value=p1, rest_value=p2, diff=p1 - p2,
                     diff_ci_low=p1 - p2 - 1.96 * se, diff_ci_high=p1 - p2 + 1.96 * se, effect=h, effect_ci_low=h_lo,
                     effect_ci_high=h_hi, effect_type="h",
                     p=stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])
            )

    out = pd.DataFrame(rows)
    out["q"] = benjamini_hochberg(out["p"].to_numpy())
    out["n_group"], out["n_rest"] = n1, n2
    return out


def composition_permutation_test(
    data: pd.DataFrame, members: pd.Series, column: str, n_perm: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Omnibus test that a categorical column's composition differs between members and the rest.

    Uses the chi-square statistic with a permutation p-value, which stays valid when some
    expected counts are small (where the usual chi-square approximation breaks down).
    """
    rng = np.random.default_rng(seed)
    table = pd.crosstab(data[column], members.to_numpy()).to_numpy().astype(float)
    exp = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    obs_stat = ((table - exp) ** 2 / np.where(exp == 0, 1, exp)).sum()

    codes = pd.factorize(data[column])[0]
    flags = members.to_numpy().astype(int)
    k = codes.max() + 1
    hits = 0
    for _ in range(n_perm):
        perm = rng.permutation(flags)
        t = np.zeros((k, 2))
        np.add.at(t, (codes, perm), 1)
        e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
        hits += (((t - e) ** 2 / np.where(e == 0, 1, e)).sum()) >= obs_stat - 1e-12
    return float(obs_stat), float((hits + 1) / (n_perm + 1))


# ------------------------------------------------------- robust radar profile
def median_mad_profile(calibrated: pd.DataFrame, members: pd.Series, conditions: Sequence[str]) -> pd.DataFrame:
    """Median and scaled MAD (1.4826 x MAD, comparable to an SD) of condition memberships.

    Medians and MADs are used instead of means and SDs because calibrated memberships are
    bounded and often skewed.
    """
    sub = calibrated.loc[members, list(conditions)]
    med = sub.median()
    mad = (sub - med).abs().median() * 1.4826
    return pd.DataFrame({"median": med, "mad_scaled": mad})
