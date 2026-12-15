"""Unit tests that need no data."""

import datetime as dt

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from npt_ledger import bsee, calibration, metrics, stats


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.round(rng.random(300), 1)  # many ties
    assert metrics.auroc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        metrics.auroc(np.ones(5), np.linspace(0, 1, 5))


def test_ece_zero_when_calibrated_by_bin():
    p = np.array([0.15] * 20 + [0.85] * 20)
    y = np.array([1] * 3 + [0] * 17 + [1] * 17 + [0] * 3)
    assert metrics.ece(y, p) == pytest.approx(0.0)


def test_wilson_known_value():
    lo, hi = metrics.wilson(5, 141)   # d3-mini at the 0.95 rule in the paper
    assert (lo, hi) == pytest.approx((0.0152, 0.0803), abs=1e-4)


def test_routing_accepts_confident_answers_only():
    r = metrics.routing(np.array([1, 0, 1, 0]), np.array([0.99, 0.02, 0.6, 0.97]))
    assert (r["accepted"], r["errors"], r["coverage"]) == (3, 1, 0.75)


def test_calibration_identity_and_platt():
    p = np.array([0.1, 0.5, 0.9])
    assert calibration.apply(p, None) == pytest.approx(p)
    spec = {"method": "platt", "params": {"a": 1.0, "b": 0.0}}
    assert calibration.apply(p, spec) == pytest.approx(p)


def test_fit_platt_recovers_parameters():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 20_000)
    y = (rng.random(z.size) < calibration.sigmoid(2.0 * z + 1.0)).astype(int)
    spec = calibration.fit_platt(calibration.sigmoid(z), y)
    assert spec["params"]["a"] == pytest.approx(2.0, rel=0.1)
    assert spec["params"]["b"] == pytest.approx(1.0, abs=0.1)


def test_holm():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_paired_bootstrap_detects_clear_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    good, noise = y + rng.normal(0, 0.3, 200), rng.random(200)
    idx = stats.boot_indices(len(y), 500, y)
    stat = lambda arr, i: metrics.auroc(y if i is None else y[i], arr if i is None else arr[i])  # noqa: E731
    r = stats.paired(stat, good, noise, idx, one_sided=True)
    assert r["diff"] > 0.3 and r["ci_lo"] > 0 and r["p"] < 0.01


def test_split_days():
    text = ("6/9/13 - RIH with BHA. Tagged cement.\n"
            "6/10/13 - Drilled to 12,000'. Approval received 6/1/13 from BSEE.\n"
            "6/11/13: Waited on weather.")
    days = bsee.split_days(text, dt.date(2013, 6, 9), dt.date(2013, 6, 15))
    assert [d for d, _ in days] == [dt.date(2013, 6, 9), dt.date(2013, 6, 10), dt.date(2013, 6, 11)]
    assert days[1][1].endswith("from BSEE.")   # the mid-line date does not split the entry
    assert days[2][1] == "Waited on weather."


def test_split_days_ignores_dates_outside_week_and_undated_text():
    assert bsee.split_days("1/1/99 - old note", dt.date(2013, 6, 9), dt.date(2013, 6, 15)) == []
    assert bsee.split_days("Drilled ahead.", dt.date(2013, 6, 9), dt.date(2013, 6, 15)) == []
