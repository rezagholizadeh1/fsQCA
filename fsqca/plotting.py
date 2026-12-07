"""Plots for fsQCA results: robust radar profiles and effect-size forest plots."""

from __future__ import annotations

from math import pi
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#1f77b4", "#d95f02", "#2e7d32", "#7b3294", "#b23a48"]


def plot_radar(
    profiles: Mapping[str, pd.DataFrame],
    labels: Sequence[str] | None = None,
    title: str = "",
    ax=None,
    colors: Sequence[str] = PALETTE,
):
    """Radar chart of median condition membership with a +/- scaled-MAD band.

    ``profiles`` maps a configuration name to the output of ``median_mad_profile``.
    """
    first = next(iter(profiles.values()))
    labels = list(labels) if labels is not None else list(first.index)
    k = len(labels)
    angles = [i / k * 2 * pi for i in range(k)] + [0.0]

    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw=dict(polar=True))

    for (name, prof), color in zip(profiles.items(), colors):
        med = prof["median"].to_numpy()
        mad = prof["mad_scaled"].to_numpy()
        upper = np.minimum(1.0, med + mad)
        lower = np.maximum(0.0, med - mad)
        close = lambda a: np.append(a, a[0])
        ax.plot(angles, close(med), color=color, lw=1.8, marker="o", ms=4, label=name)
        ax.fill_between(angles, close(lower), close(upper), color=color, alpha=0.13)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.tick_params(axis="x", pad=12)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color="#777777")
    ax.set_rlabel_position(30)
    ax.grid(color="#dddddd", lw=0.7)
    ax.spines["polar"].set_color("#dddddd")
    if title:
        ax.set_title(title, pad=22, fontsize=12)
    ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.1), frameon=False, fontsize=9)
    return ax


def plot_profile_forest(table: pd.DataFrame, title: str = "", ax=None, q_threshold: float = 0.05):
    """Standardised effects (Cohen's d / h) with 95% CIs; filled markers pass the FDR threshold."""
    t = table.reset_index(drop=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.38 * len(t) + 1.4))
    y = np.arange(len(t))[::-1]
    sig = t["q"] < q_threshold
    for yi, (_, r), s in zip(y, t.iterrows(), sig):
        color = "#d95f02" if s else "#777777"
        ax.plot([r.effect_ci_low, r.effect_ci_high], [yi, yi], color=color, lw=1.6)
        ax.plot(r.effect, yi, "o", color=color, mfc=color if s else "white", ms=6.5, mew=1.4)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["variable"], fontsize=9)
    ax.set_xlabel("Standardised effect: Cohen's d (continuous) or h (shares), members minus rest")
    ax.grid(axis="x", alpha=0.25)
    ax.set_title(title, fontsize=11, loc="left")
    return ax
