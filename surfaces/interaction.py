"""Parametric interaction models and out-of-sample model comparison."""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .locallinear import LocalLinear


def design(Z: np.ndarray, order: int) -> np.ndarray:
    """Design matrix with all interactions up to ``order`` among the columns of ``Z`` (plus intercept)."""
    n, k = Z.shape
    cols = [np.ones(n)]
    for r in range(1, order + 1):
        for idx in combinations(range(k), r):
            cols.append(np.prod(Z[:, idx], axis=1))
    return np.column_stack(cols)


def term_names(x_cols: Sequence[str], order: int) -> list[str]:
    names = ["const"]
    for r in range(1, order + 1):
        for idx in combinations(range(len(x_cols)), r):
            names.append(":".join(x_cols[i] for i in idx))
    return names


class InteractionModel:
    """OLS with interactions up to ``order`` on standardised predictors, with robust (HC3) errors."""

    def __init__(self, x_cols: Sequence[str], y_col: str, order: int = 3):
        self.x_cols, self.y_col, self.order = list(x_cols), y_col, order

    def fit(self, df: pd.DataFrame) -> "InteractionModel":
        X = df[self.x_cols].to_numpy(float)
        self.mean_, self.sd_ = X.mean(0), X.std(0, ddof=0)
        D = design((X - self.mean_) / self.sd_, self.order)
        self.names_ = term_names(self.x_cols, self.order)
        self.result_ = sm.OLS(df[self.y_col].to_numpy(float), D).fit(cov_type="HC3")
        self.ols_ = sm.OLS(df[self.y_col].to_numpy(float), D).fit()   # classical fit, for F-tests
        return self

    def predict(self, Xq) -> np.ndarray:
        Z = (np.asarray(Xq, float) - self.mean_) / self.sd_
        return design(Z, self.order) @ self.result_.params

    def coef_table(self) -> pd.DataFrame:
        r = self.result_
        ci = r.conf_int()
        return pd.DataFrame(
            {"coef": r.params, "robust_se": r.bse, "ci_low": ci[:, 0], "ci_high": ci[:, 1], "p": r.pvalues},
            index=self.names_,
        )


def nested_f_test(small: InteractionModel, big: InteractionModel) -> tuple[float, float, int]:
    """F-test for the extra interaction terms in ``big`` (classical OLS fits)."""
    f, p, df_diff = big.ols_.compare_f_test(small.ols_)
    return float(f), float(p), int(df_diff)


def cv_model_comparison(
    df: pd.DataFrame,
    x_cols: Sequence[str],
    y_col: str,
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    """Repeated K-fold out-of-sample RMSE for nested parametric models and local-linear smoothing.

    The local-linear bandwidth is re-selected by leave-one-out CV *inside each training fold*,
    so the comparison is not contaminated by the test data.
    """
    rng = np.random.default_rng(seed)
    X = df[x_cols].to_numpy(float)
    y = df[y_col].to_numpy(float)
    n = len(y)
    models = ["Main effects only", "+ two-way interactions", "+ three-way interaction", "Local-linear smoother"]
    errs = {m: [] for m in models}
    for _ in range(n_repeats):
        folds = np.array_split(rng.permutation(n), n_splits)
        sq = {m: np.zeros(n) for m in models}
        for te in folds:
            tr = np.setdiff1d(np.arange(n), te)
            mu, sd = X[tr].mean(0), X[tr].std(0)
            Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            for order, name in zip((1, 2, 3), models[:3]):
                beta = np.linalg.lstsq(design(Ztr, order), y[tr], rcond=None)[0]
                sq[name][te] = (y[te] - design(Zte, order) @ beta) ** 2
            ll = LocalLinear().fit(X[tr], y[tr])
            sq[models[3]][te] = (y[te] - ll.predict(X[te]).estimate) ** 2
        for m in models:
            errs[m].append(np.sqrt(sq[m].mean()))
    return pd.DataFrame(
        {"rmse_mean": {m: np.mean(v) for m, v in errs.items()}, "rmse_sd_across_repeats": {m: np.std(v, ddof=1) for m, v in errs.items()}}
    )
