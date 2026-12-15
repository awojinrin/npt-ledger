"""Detection, calibration and routing metrics, as defined in the paper."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

ACCEPT = 0.95  # routing rule: accept an answer when calibrated confidence max(p, 1 - p) >= 0.95


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney form; ties count one half)."""
    y = np.asarray(y).astype(int)
    r = rankdata(p)
    npos = y.sum()
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        raise ValueError("AUROC needs both classes")
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """Wilson score interval for k errors in n trials (None when n is 0)."""
    if n == 0:
        return None
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (round(float(c - h), 4), round(float(c + h), 4))


def accepted(q: np.ndarray, threshold: float = ACCEPT) -> np.ndarray:
    """Boolean mask of answers the routing rule accepts."""
    q = np.asarray(q, dtype=float)
    return np.maximum(q, 1 - q) >= threshold


def routing(y: np.ndarray, q: np.ndarray, threshold: float = ACCEPT) -> dict:
    """Coverage and error among accepted answers for calibrated probabilities q."""
    y, q = np.asarray(y).astype(int), np.asarray(q, dtype=float)
    acc = accepted(q, threshold)
    k = int(((q[acc] >= 0.5).astype(int) != y[acc]).sum())
    n = int(acc.sum())
    return {"threshold": threshold, "coverage": round(float(acc.mean()), 4), "accepted": n, "errors": k,
            "error": round(k / n, 4) if n else None, "error_wilson95": wilson(k, n)}
