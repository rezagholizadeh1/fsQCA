"""Visualising a three-predictor response surface on the faces of its bounding cube."""

from __future__ import annotations

from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize


def cube_face_grids(lo: Sequence[float], hi: Sequence[float], n: int = 40) -> list[dict]:
    """The six faces of the box [lo, hi]; each holds an n x n grid of 3-D coordinates."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    faces = []
    for fixed in range(3):
        free = [a for a in range(3) if a != fixed]
        g1 = np.linspace(lo[free[0]], hi[free[0]], n)
        g2 = np.linspace(lo[free[1]], hi[free[1]], n)
        G1, G2 = np.meshgrid(g1, g2, indexing="ij")
        for side, val in (("min", lo[fixed]), ("max", hi[fixed])):
            coords = np.empty((n, n, 3))
            coords[..., free[0]], coords[..., free[1]], coords[..., fixed] = G1, G2, val
            faces.append(dict(fixed=fixed, side=side, free=tuple(free), coords=coords))
    return faces


def evaluate_faces(faces: list[dict], predict: Callable[[np.ndarray], np.ndarray], mask_fn: Callable[[np.ndarray], np.ndarray] | None = None) -> list[np.ndarray]:
    """Evaluate ``predict`` on every face; cells where ``mask_fn`` is False become NaN."""
    out = []
    for f in faces:
        flat = f["coords"].reshape(-1, 3)
        v = np.asarray(predict(flat), float)
        if mask_fn is not None:
            v = np.where(mask_fn(flat), v, np.nan)
        out.append(v.reshape(f["coords"].shape[:2]))
    return out


def _bounds(values: list[np.ndarray]) -> tuple[float, float]:
    allv = np.concatenate([v[~np.isnan(v)].ravel() for v in values])
    return float(allv.min()), float(allv.max())


def plot_face_heatmaps(faces, values, names: Sequence[str], title: str = "", cmap: str = "viridis", vlim=None, label: str = "Estimated outcome"):
    """Six heatmaps (one per cube face), laid out as rows = fixed predictor, columns = low / high."""
    vmin, vmax = vlim or _bounds(values)
    fig, axes = plt.subplots(3, 2, figsize=(8, 10.5), constrained_layout=True)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#e6e6e6")
    for f, v in zip(faces, values):
        row, col = f["fixed"], 0 if f["side"] == "min" else 1
        ax = axes[row, col]
        i, j = f["free"]
        x = f["coords"][:, 0, i]
        y = f["coords"][0, :, j]
        im = ax.pcolormesh(x, y, np.ma.masked_invalid(v).T, cmap=cmap_obj, vmin=vmin, vmax=vmax, shading="auto")
        ax.set_xlabel(names[i])
        ax.set_ylabel(names[j])
        ax.set_title(f"{names[f['fixed']]} = {f['side']}", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.7, label=label)
    if title:
        fig.suptitle(title, fontsize=12)
    return fig


def plot_cube_views(faces, values, names: Sequence[str], title: str = "", cmap: str = "viridis", vlim=None, label: str = "Estimated outcome", views=((24, 235), (24, 55))):
    """The cube's faces drawn in 3-D from two opposite viewpoints (together they show all six faces)."""
    vmin, vmax = vlim or _bounds(values)
    norm = Normalize(vmin, vmax)
    cmap_obj = plt.get_cmap(cmap)
    fig = plt.figure(figsize=(12, 5.6))
    for k, (elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for f, v in zip(faces, values):
            c = f["coords"]
            rgba = cmap_obj(norm(np.nan_to_num(v, nan=vmin)))
            rgba[np.isnan(v)] = (0.9, 0.9, 0.9, 1.0)
            ax.plot_surface(c[..., 0], c[..., 1], c[..., 2], facecolors=rgba, shade=False, rstride=1, cstride=1, antialiased=False, linewidth=0)
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
        ax.set_zlabel(names[2])
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1))
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap_obj)
    fig.colorbar(mappable, ax=fig.axes, shrink=0.65, label=label, pad=0.02)
    if title:
        fig.suptitle(title, fontsize=12)
    return fig
