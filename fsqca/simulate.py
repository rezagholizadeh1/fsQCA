"""Synthetic firm-survey data with a *known* configurational structure.

The shipped sample (``data/firm_survey_sample.csv``) is simulated; no real
respondent data are included.

Data-generating process
-----------------------
* Four organisational drivers (people, process, technology, culture) are
  positively correlated and observed as 1-7 composite scores.
* The outcome membership is generated from two *sufficient configurations*:

      A:  people * process
      B:  technology * process * culture

  y_true = 0.10 + 0.80 * max(A, B) + 0.10 * mean(drivers) + noise

  so the correct answer is known and analysis code can be validated against it.
* Firm characteristics are linked to the configurations (A-type firms tend to
  be larger, B-type firms younger and more often in technology), so the profiling
  step has genuine signal to find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calibration import calibrate_frame

DRIVERS = ["people", "process", "technology", "culture"]
INDUSTRIES = ["technology", "services", "manufacturing", "retail", "finance", "healthcare", "education", "government"]
BASE_INDUSTRY_WEIGHTS = np.array([0.18, 0.22, 0.16, 0.14, 0.10, 0.08, 0.06, 0.06])
TRUE_CONFIGURATIONS = ["people*process", "process*technology*culture"]


def simulate_firms(n: int = 150, seed: int = 7, rho: float = 0.35) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cov = np.full((4, 4), rho) + (1 - rho) * np.eye(4)
    z = rng.multivariate_normal(np.zeros(4), cov, size=n)
    raw = np.clip(4.0 + 1.0 * z, 1, 7)
    df = pd.DataFrame(np.round(raw, 2), columns=DRIVERS)

    # set-theoretic truth, using the same calibration the analysis will use
    cal, _ = calibrate_frame(df, DRIVERS)
    cfg_a = np.minimum(cal["people"], cal["process"]).to_numpy()
    cfg_b = np.minimum.reduce([cal["technology"].to_numpy(), cal["process"].to_numpy(), cal["culture"].to_numpy()])
    y_true = np.clip(0.10 + 0.80 * np.maximum(cfg_a, cfg_b) + 0.10 * cal[DRIVERS].mean(axis=1).to_numpy() + rng.normal(0, 0.07, n), 0.01, 0.99)
    df["capability"] = np.round(np.clip(1 + 6 * y_true + rng.normal(0, 0.25, n), 1, 7), 2)

    # firm characteristics, correlated with the configurations
    size = np.exp(np.log(120) + 0.9 * rng.normal(size=n) + 1.5 * (cfg_a - 0.4))
    age = np.exp(np.log(15) + 0.6 * rng.normal(size=n) - 0.9 * (cfg_b - 0.3))
    weights = np.tile(BASE_INDUSTRY_WEIGHTS, (n, 1))
    weights[:, 0] *= np.exp(2.0 * (cal["technology"].to_numpy() - 0.5))
    weights[:, 4] *= np.exp(1.2 * (cfg_a - 0.4))
    weights /= weights.sum(axis=1, keepdims=True)
    industry = np.array([rng.choice(INDUSTRIES, p=w) for w in weights])

    df.insert(0, "firm_id", np.arange(1, n + 1))
    df["firm_size"] = np.maximum(np.round(size), 5).astype(int)
    df["firm_age"] = np.maximum(np.round(age), 1).astype(int)
    df["industry"] = industry
    df["customer_type"] = np.where(rng.random(n) < 0.45, "B2C", "B2B")
    df["revenue_source"] = np.where(rng.random(n) < 0.5, "services", "products")
    df["dm_team_size"] = 1 + rng.poisson(2 + 1.5 * np.log10(df["firm_size"]))
    df["market_dynamism"] = np.round(np.clip(4 + rng.normal(size=n) + 0.8 * (cfg_b - 0.3), 1, 7), 2)
    return df
