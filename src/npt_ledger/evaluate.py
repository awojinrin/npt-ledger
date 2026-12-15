"""Score systems on the benchmark exactly as in the paper.

Evaluation sets (from the pre-registration):
- Detection set: test split, random stratum, gold label yes or no (197 units, 55 with NPT).
- Cause set: test split, gold NPT with a primary cause, both strata (151 units).
- Held-out operator set: the operator withheld from all fitting, gold yes or no (30 units).

Detection is scored on raw probabilities (AUROC is unchanged by calibration). Calibration, Brier score and
routing use calibrated probabilities from the frozen calibrator, when the system has one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import calibration, metrics, stats
from .data import Release

NO_NPT = "no_npt"


def detection_set(bench: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    d = bench[bench["split"].eq(split) & bench["labeled"] & bench["contains_npt"].isin(["yes", "no"])]
    if split != "heldout_operator":
        d = d[d["stratum"].eq("random")]
    return d.assign(y=d["contains_npt"].eq("yes").astype(int))


def cause_set(bench: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    return bench[bench["split"].eq(split) & bench["contains_npt"].eq("yes") & bench["primary_category"].fillna("").ne("")]


def _join(units: pd.DataFrame, preds: pd.DataFrame, spec: dict | None) -> pd.DataFrame:
    """Attach raw p, calibrated p and cause predictions; drop units the system did not answer."""
    p = preds.assign(p_cal=calibration.apply(preds["p_npt"].to_numpy(float), spec))
    cols = ["p_npt", "p_cal"] + (["pred_category"] if "pred_category" in p.columns else [])
    d = units.join(p[cols], on="unit")
    return d[d["p_npt"].notna()]


def score(units: pd.DataFrame, preds: pd.DataFrame, spec: dict | None = None,
          n_boot: int = 2_000, seed: int = stats.SEED + 1) -> dict:
    """Descriptive detection metrics for one system on a detection set.

    `preds` is indexed by unit and has column p_npt (probability the entry records NPT).
    """
    d = _join(units, preds, spec)
    y, p, q = d["y"].to_numpy(), d["p_npt"].to_numpy(float), d["p_cal"].to_numpy()
    idx = stats.boot_indices(len(y), n_boot, y, seed)
    boot = [metrics.auroc(y[i], p[i]) for i in idx]
    return {"n": len(y), "pos": int(y.sum()), "auroc": round(metrics.auroc(y, p), 4),
            "auroc_lo": round(float(np.percentile(boot, 2.5)), 4), "auroc_hi": round(float(np.percentile(boot, 97.5)), 4),
            "brier_cal": round(metrics.brier(y, q), 4), "ece_cal": round(metrics.ece(y, q), 4),
            **{f"{k}@0.95": v for k, v in metrics.routing(y, q).items() if k != "threshold"}}


def score_causes(units: pd.DataFrame, preds: pd.DataFrame) -> dict:
    """Cause accuracy and macro-F1 on gold NPT units. A missing or 'no_npt' answer counts as wrong."""
    gold = units["primary_category"].to_numpy()
    pred = units["unit"].map(preds["pred_category"]).fillna(NO_NPT).to_numpy()
    return {"n": len(gold), "accuracy": round(float((pred == gold).mean()), 4),
            "macro_f1": round(f1_score(gold, pred, average="macro", zero_division=0), 4),
            "said_no_npt": int((pred == NO_NPT).sum())}


def score_all(rel: Release, n_boot: int = 2_000) -> pd.DataFrame:
    """Descriptive table for every released system (the paper's Fig. 1 and appendix table)."""
    det = detection_set(rel.benchmark)
    rows = [{"system": s, **score(det, rel.predictions(s), rel.calibrator(s), n_boot)} for s in rel.systems()]
    return pd.DataFrame(rows).sort_values("auroc", ascending=False, ignore_index=True)


def _auc_test(det: pd.DataFrame, rel: Release, a: str, b: str, one_sided: bool, n_boot: int) -> dict:
    da, db = _join(det, rel.predictions(a), None), _join(det, rel.predictions(b), None)
    common = da.index.intersection(db.index)
    da, db = da.loc[common], db.loc[common]
    y = da["y"].to_numpy()
    idx = stats.boot_indices(len(y), n_boot, y)
    stat = lambda arr, i: metrics.auroc(y if i is None else y[i], arr if i is None else arr[i])  # noqa: E731
    r = stats.paired(stat, da["p_npt"].to_numpy(float), db["p_npt"].to_numpy(float), idx, one_sided)
    return {"metric": "AUROC", "n": len(y), "value_a": round(metrics.auroc(y, da.p_npt.to_numpy(float)), 4),
            "value_b": round(metrics.auroc(y, db.p_npt.to_numpy(float)), 4), **r}


def confirmatory(rel: Release, n_boot: int = stats.B_CONFIRMATORY) -> pd.DataFrame:
    """Re-run the five pre-registered paired comparisons (C1, C2, C4, C5, C6) with Holm correction."""
    pre = rel.calibration["preregistered"]
    best, gem, d3, cat = (pre["best_decision_model"], pre["best_hosted_decision_model"],
                          pre["best_local_decision_model"], pre["category_model"])
    det = detection_set(rel.benchmark)
    bsee = det[det["source"].str.startswith("BSEE")]
    rows = [
        {"id": "C1", "a": best, "b": "drillscribe", "set": "BSEE", **_auc_test(bsee, rel, best, "drillscribe", True, n_boot)},
        {"id": "C2", "a": gem, "b": d3, "set": "all", **_auc_test(det, rel, gem, d3, False, n_boot)},
    ]
    pos = cause_set(rel.benchmark)
    ga = pos["primary_category"].to_numpy()
    pa = pos["unit"].map(rel.predictions(cat)["pred_category"]).fillna(NO_NPT).to_numpy()
    pk = pos["unit"].map(rel.predictions("keyword")["pred_category"]).fillna(NO_NPT).to_numpy()
    rng = np.random.default_rng(stats.SEED)
    cidx = [rng.integers(0, len(ga), len(ga)) for _ in range(n_boot)]
    f1 = lambda pr, i: f1_score(ga if i is None else ga[i], pr if i is None else pr[i], average="macro", zero_division=0)  # noqa: E731
    rows.append({"id": "C4", "a": cat, "b": "keyword", "set": "test NPT units", "metric": "macro-F1", "n": len(ga),
                 "value_a": round(f1(pa, None), 4), "value_b": round(f1(pk, None), 4), **stats.paired(f1, pa, pk, cidx, True)})
    for cid, a in (("C5", "lr_dev153"), ("C6", "phase7b/distill_consensus_n20000")):
        rows.append({"id": cid, "a": a, "b": d3, "set": "all", **_auc_test(det, rel, a, d3, False, n_boot)})
    adj = stats.holm({r["id"]: r["p"] for r in rows})
    for r in rows:
        r["p_holm"] = round(adj[r["id"]], 4)
        r["p"] = round(r["p"], 4)
    return pd.DataFrame(rows)


def cascade(rel: Release, threshold: float = metrics.ACCEPT) -> dict:
    """Two-stage routing (C3): accept d3-mini when confident, else Gemini when confident, else a person."""
    pre = rel.calibration["preregistered"]["cascade"]
    det = detection_set(rel.benchmark)
    a = _join(det, rel.predictions(pre["stage1"]), rel.calibrator(pre["stage1"]))
    b = _join(det, rel.predictions(pre["stage2"]), rel.calibrator(pre["stage2"]))
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    y, qa, qb = a["y"].to_numpy(), a["p_cal"].to_numpy(), b["p_cal"].to_numpy()
    s1 = metrics.accepted(qa, threshold)
    s2 = ~s1 & metrics.accepted(qb, threshold)
    errs = int(((qa[s1] >= .5) != y[s1]).sum() + ((qb[s2] >= .5) != y[s2]).sum())
    n_acc = int(s1.sum() + s2.sum())
    return {"n": len(y), "stage1_accepted": int(s1.sum()), "stage2_accepted": int(s2.sum()), "to_human": len(y) - n_acc,
            "coverage": round(n_acc / len(y), 4), "error": round(errs / n_acc, 4), "error_wilson95": metrics.wilson(errs, n_acc)}
