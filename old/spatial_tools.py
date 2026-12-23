"""Shared spatial functions for the Moonlight–Dixie notebooks.

Keep this file in the project root (Moonlight_Dixie_Fires/), next to the notebooks,
and import it with:  from spatial_tools import moran_correlogram
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def moran_correlogram(xy, values, step_m=270, max_m=8000, n_perm=999, seed=42):
    """Moran's I by distance class, with permutation p-values.

    xy      : array of point coordinates in meters, shape (n points, 2)
    values  : the variable at the points (e.g. Dixie RBR, or model residuals)
    step_m  : width of the distance classes; classes are centered on step, 2*step, ...
              (270 m = one grid spacing: the first class holds side and diagonal neighbors)
    max_m   : largest distance considered
    n_perm  : number of shuffles for the p-values (999 = PySAL/esda default)
    seed    : random seed, so the p-values are reproducible

    Returns a table with one row per distance class: distance (km, class center),
    Moran's I, p-value (one-sided: neighbors more alike than chance) and number of pairs.
    """
    xy = np.asarray(xy, dtype=float)
    z = np.asarray(values, dtype=float)
    z = z - z.mean()                                        # centered values
    n = len(z)
    rng = np.random.default_rng(seed)

    # All pairs of points closer than max_m, with their distance; each pair once
    tree = cKDTree(xy)
    pairs = tree.sparse_distance_matrix(tree, max_m, output_type="ndarray")
    pairs = pairs[pairs["i"] < pairs["j"]]
    pi, pj, dist = pairs["i"], pairs["j"], pairs["v"]

    # Class edges: step/2, 3*step/2, ... so classes are centered on step, 2*step, ...
    edges = np.arange(step_m / 2, max_m + step_m, step_m)

    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dist >= lo) & (dist < hi)                      # pairs in this distance class
        i, j = pi[m], pj[m]
        if len(i) == 0:
            continue

        # Moran's I with binary weights (each pair in the class counts as neighbors):
        # n * sum(z_i * z_j over pairs) / (number of pairs * sum(z^2))
        def moran(v):
            return n * np.sum(v[i] * v[j]) / (len(i) * np.sum(v ** 2))

        obs = moran(z)
        # Shuffle the values among the points n_perm times: Moran's I with no spatial pattern
        perm = np.array([moran(rng.permutation(z)) for _ in range(n_perm)])
        p_val = (np.sum(perm >= obs) + 1) / (n_perm + 1)

        rows.append({"distance_km": (lo + hi) / 2000, "moran_i": obs,
                     "p_value": p_val, "pairs": len(i)})

    return pd.DataFrame(rows)


def plot_correlogram(ax, table, label, color, alpha=0.05):
    """Draw one correlogram on ax: filled dots p < alpha, open dots not significant."""
    sig = table["p_value"] < alpha
    ax.plot(table["distance_km"], table["moran_i"], color=color, linewidth=0.8, label=label)
    ax.scatter(table["distance_km"][sig], table["moran_i"][sig], color=color, zorder=3)
    ax.scatter(table["distance_km"][~sig], table["moran_i"][~sig],
               facecolors="none", edgecolors=color, zorder=3)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Distance between points (km)")
    ax.set_ylabel("Moran's I")
