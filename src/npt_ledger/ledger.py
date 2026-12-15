"""Aggregate the ledger.

The NPT share of a group is the mean calibrated probability over its report-days: the expected fraction of
report-days that record NPT. It is not the share of rig time (see the paper, "Report-days versus rig time").
"""

from __future__ import annotations

import pandas as pd

P_COLS = {"d3mini": "p_npt_d3mini", "distilled_lr": "p_npt_distilled_lr"}
GULF = "BSEE (US Gulf of Mexico)"


def share(ledger: pd.DataFrame, by: str | list[str], min_days: int = 0) -> pd.DataFrame:
    """Report-days, expected NPT days and NPT share per group, for both ledger columns."""
    g = ledger.groupby(by, observed=True)
    out = pd.DataFrame({"report_days": g.size()})
    for name, col in P_COLS.items():
        out[f"npt_days_{name}"] = g[col].sum().round(1)
        out[f"npt_share_{name}"] = g[col].mean().round(4)
    out["agree_at_0.5"] = g.apply(lambda d: ((d.p_npt_d3mini >= .5) == (d.p_npt_distilled_lr >= .5)).mean(),
                                  include_groups=False).round(4)
    return out[out["report_days"] >= min_days].reset_index()


def by_source(ledger: pd.DataFrame) -> pd.DataFrame:
    total = share(ledger.assign(source="All"), "source")
    return pd.concat([share(ledger, "source"), total], ignore_index=True)


def by_operator(ledger: pd.DataFrame, source: str = GULF, min_days: int = 5_000) -> pd.DataFrame:
    """Gulf of Mexico operator groups with at least `min_days` report-days (31 groups in the paper)."""
    return share(ledger[ledger["source"].eq(source)], "operator_code", min_days).sort_values(
        "npt_share_d3mini", ignore_index=True)


def by_year(ledger: pd.DataFrame, source: str = GULF) -> pd.DataFrame:
    return share(ledger[ledger["source"].eq(source) & ledger["year"].notna()], "year")
