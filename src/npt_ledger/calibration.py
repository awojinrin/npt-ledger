"""Probability calibration: temperature scaling (1 parameter) and Platt scaling (2 parameters).

A calibrator is a dict {"method": "none" | "temperature" | "platt", "params": {...}}, the format used in
calibration_v1.json. Both maps act on the model's log-odds z = log(p / (1 - p)):

    temperature:  p' = sigmoid(z / T)
    platt:        p' = sigmoid(a * z + b),  a > 0
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-3  # probabilities are clipped to [EPS, 1 - EPS], as in the paper


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def apply(p: np.ndarray, spec: dict | None) -> np.ndarray:
    """Calibrate probabilities with a frozen spec. None or method 'none' returns the clipped input."""
    p = np.asarray(p, dtype=float)
    if spec is None or spec.get("method", "none") == "none":
        return np.clip(p, EPS, 1 - EPS)
    z = logit(p)
    if spec["method"] == "temperature":
        q = sigmoid(z / spec["params"]["T"])
    elif spec["method"] == "platt":
        q = sigmoid(spec["params"]["a"] * z + spec["params"]["b"])
    else:
        raise ValueError(f"unknown calibration method: {spec['method']}")
    return np.clip(q, EPS, 1 - EPS)


def _nll(q: np.ndarray, y: np.ndarray) -> float:
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def fit_temperature(p: np.ndarray, y: np.ndarray) -> dict:
    """Fit T > 0 by minimizing log loss."""
    z, y = logit(p), np.asarray(y, dtype=float)
    res = minimize(lambda v: _nll(sigmoid(z / np.exp(v[0])), y), x0=[0.0], method="Nelder-Mead")
    return {"method": "temperature", "params": {"T": float(np.exp(res.x[0]))}}


def fit_platt(p: np.ndarray, y: np.ndarray) -> dict:
    """Fit a > 0 and b by minimizing log loss. The slope is kept positive so calibration can rescale a
    model's confidence but never reverse its ranking."""
    z, y = logit(p), np.asarray(y, dtype=float)
    res = minimize(lambda v: _nll(sigmoid(np.exp(v[0]) * z + v[1]), y), x0=[0.0, 0.0], method="Nelder-Mead")
    return {"method": "platt", "params": {"a": float(np.exp(res.x[0])), "b": float(res.x[1])}}
