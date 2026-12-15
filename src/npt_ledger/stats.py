"""Paired bootstrap comparisons and Holm correction, exactly as pre-registered for the paper.

Conventions:
- Resample units with replacement; resamples containing only one class are redrawn (AUROC needs both).
- One-sided p = (1 + #{diff <= 0}) / (B + 1). Two-sided p = min(1, 2 * min of the two one-sided p's).
- 95% CI = 2.5th and 97.5th percentiles of the bootstrap differences.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

SEED = 20261120  # fixed in the pre-registration
B_CONFIRMATORY = 10_000

Stat = Callable[[np.ndarray, np.ndarray | None], float]


def boot_indices(n: int, b: int, y: np.ndarray | None = None, seed: int = SEED) -> list[np.ndarray]:
    """b index vectors of length n. If y is given, keep only resamples with both classes present."""
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    while len(out) < b:
        i = rng.integers(0, n, n)
        if y is None or 0 < y[i].sum() < n:
            out.append(i)
    return out


def paired(stat: Stat, a: np.ndarray, b: np.ndarray, idx: list[np.ndarray], one_sided: bool) -> dict:
    """Bootstrap the difference stat(a) - stat(b). For one-sided tests, a is expected to be larger.

    `stat(arr, i)` returns the statistic on arr (and the matching labels) restricted to index vector i,
    or on everything when i is None.
    """
    obs = stat(a, None) - stat(b, None)
    d = np.array([stat(a, i) - stat(b, i) for i in idx])
    p_le = (1 + (d <= 0).sum()) / (len(d) + 1)
    p_ge = (1 + (d >= 0).sum()) / (len(d) + 1)
    p = p_le if one_sided else min(1.0, 2 * min(p_le, p_ge))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": round(float(obs), 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4), "p": float(p)}


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p values."""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, adj, run = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p))
        adj[name] = run
    return adj
