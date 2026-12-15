"""Checks that the released data reproduce the paper's numbers. Skipped unless NPT_LEDGER_DATA is set."""

import os

import pytest

from npt_ledger import evaluate, ledger
from npt_ledger.data import Release

pytestmark = pytest.mark.skipif(not os.environ.get("NPT_LEDGER_DATA"), reason="set NPT_LEDGER_DATA to the release folder")


@pytest.fixture(scope="module")
def rel():
    return Release.open()


def test_evaluation_sets(rel):
    det = evaluate.detection_set(rel.benchmark)
    assert (len(det), det.y.sum()) == (197, 55)
    assert len(evaluate.cause_set(rel.benchmark)) == 151
    held = evaluate.detection_set(rel.benchmark, "heldout_operator")
    assert (len(held), held.y.sum()) == (30, 12)


def test_confirmatory_table(rel):
    c = evaluate.confirmatory(rel).set_index("id")
    assert c.loc["C1", ["value_a", "value_b"]].tolist() == pytest.approx([0.9265, 0.5098])
    assert c.loc["C2", "diff"] == pytest.approx(-0.017)
    assert c.loc["C4", ["value_a", "value_b"]].tolist() == pytest.approx([0.4961, 0.3545])
    assert c.loc["C5", "diff"] == pytest.approx(-0.1255)
    assert c.loc["C6", "diff"] == pytest.approx(-0.0227)
    # Same seed and resampling as the paper: p values match exactly
    assert c["p_holm"].tolist() == pytest.approx([0.0005, 0.2484, 0.0024, 0.0008, 0.2484])


def test_cascade(rel):
    c = evaluate.cascade(rel)
    assert (c["coverage"], c["error"]) == pytest.approx((0.8629, 0.0412))


def test_ledger_headline(rel):
    src = ledger.by_source(rel.ledger).set_index("source")
    assert src.loc["All", "report_days"] == 835_418
    assert src.loc["All", "npt_share_d3mini"] == pytest.approx(0.228, abs=5e-4)
    assert src.loc["All", "npt_share_distilled_lr"] == pytest.approx(0.255, abs=5e-4)
    assert len(ledger.by_operator(rel.ledger)) == 31
