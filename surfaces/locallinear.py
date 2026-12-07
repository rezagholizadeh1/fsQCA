"""Local-linear kernel regression with effective sample size and pointwise bands.

At a query point x0 the estimator fits a weighted least-squares plane

    y_i  ~  b0 + b1'(x_i - x0),        weights  w_i = exp(-||z_i - z0||^2 / (2 h^2))

on *standardised* predictors z, and reports b0 as the estimate of E[y | x0]. Every estimate is a
linear smoother, y_hat(x0) = sum_i L_i(x0) y_i, which gives three things cheaply:

* leave-one-out cross-validation for choosing the bandwidth h (no refitting needed),
* an approximate pointwise standard error, sigma * ||L(x0)||,
* the *effective local sample size*  n_eff = (sum w)^2 / sum w^2, which says how many
  observations actually inform the estimate at x0. Regions with small n_eff should not be
  interpreted (the estimate there is extrapolation).

Bands are approximate: they ignore smoothing bias, so they describe sampling noise around
the smoothed surface, not around the true regression function.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LocalLinearPrediction:
    estimate: np.ndarray
    se: np.ndarray
    n_eff: np.ndarray

    def band(self, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
        return self.estimate - z * self.se, self.estimate + z * self.se


class LocalLinear:
    """Gaussian-kernel local-linear regression in several dimensions."""

    def __init__(self, bandwidth: float | None = None, bandwidth_grid=(0.35, 0.5, 0.7, 0.9, 1.2, 1.6, 2.2), ridge: float = 1e-8):
        self.bandwidth = bandwidth
        self.bandwidth_grid = tuple(bandwidth_grid)
        self.ridge = ridge

    # ------------------------------------------------------------- internals
    def _smoother(self, Zq: np.ndarray, h: float, chunk: int = 400) -> tuple[np.ndarray, np.ndarray]:
        """Smoother weights L (m x n) and effective sample sizes for query points Zq (m x d)."""
        n, d = self.Z_.shape
        L = np.empty((len(Zq), n))
        neff = np.empty(len(Zq))
        e1 = np.zeros(d + 1)
        e1[0] = 1.0
        for s in range(0, len(Zq), chunk):
            q = Zq[s:s + chunk]
            D = self.Z_[None, :, :] - q[:, None, :]                      # m x n x d
            w = np.exp(-0.5 * (D**2).sum(-1) / h**2)                     # m x n
            Xa = np.concatenate([np.ones(D.shape[:2] + (1,)), D], axis=2)  # m x n x (d+1)
            A = np.einsum("mn,mni,mnj->mij", w, Xa, Xa) + self.ridge * np.eye(d + 1)
            a = np.linalg.solve(A, np.broadcast_to(e1, (len(q), d + 1))[..., None])[..., 0]  # A^-1 e1
            L[s:s + chunk] = np.einsum("mi,mni->mn", a, Xa) * w
            sw = w.sum(1)
            neff[s:s + chunk] = sw**2 / (w**2).sum(1)
        return L, neff

    def _loo_cv(self, h: float) -> float:
        L, _ = self._smoother(self.Z_, h)
        fitted = L @ self.y_
        hii = np.diag(L)
        resid = (self.y_ - fitted) / np.clip(1 - hii, 1e-6, None)
        return float(np.mean(resid**2))

    # ------------------------------------------------------------------ API
    def fit(self, X, y) -> "LocalLinear":
        X = np.asarray(X, float)
        self.mean_, self.sd_ = X.mean(0), X.std(0, ddof=0)
        self.Z_ = (X - self.mean_) / self.sd_
        self.y_ = np.asarray(y, float)
        if self.bandwidth is None:
            self.cv_scores_ = {h: self._loo_cv(h) for h in self.bandwidth_grid}
            self.bandwidth_ = min(self.cv_scores_, key=self.cv_scores_.get)
        else:
            self.bandwidth_ = float(self.bandwidth)
        L, _ = self._smoother(self.Z_, self.bandwidth_)
        resid = self.y_ - L @ self.y_
        I_L = np.eye(len(self.y_)) - L
        delta = np.trace(I_L.T @ I_L)                      # residual degrees of freedom
        self.sigma_ = float(np.sqrt((resid**2).sum() / delta))
        self.edf_ = float(np.trace(L))                     # equivalent number of parameters
        return self

    def predict(self, Xq) -> LocalLinearPrediction:
        Zq = (np.asarray(Xq, float) - self.mean_) / self.sd_
        L, neff = self._smoother(Zq, self.bandwidth_)
        return LocalLinearPrediction(L @ self.y_, self.sigma_ * np.sqrt((L**2).sum(1)), neff)
