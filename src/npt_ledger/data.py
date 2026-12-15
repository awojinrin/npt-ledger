"""Load the released data files.

The data are published separately (see README). Point to them with the `data_dir` argument or the
NPT_LEDGER_DATA environment variable.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

ENV_VAR = "NPT_LEDGER_DATA"


def resolve(data_dir: str | Path | None = None) -> Path:
    """Return the data directory, from the argument or NPT_LEDGER_DATA."""
    d = Path(data_dir or os.environ.get(ENV_VAR, ""))
    if not (d / "benchmark_v1.parquet").exists():
        raise FileNotFoundError(f"release data not found in '{d}'. Pass data_dir or set {ENV_VAR}.")
    return d


@dataclass
class Release:
    """Lazy access to every file in the data release."""

    root: Path
    _preds: dict = field(default_factory=dict, repr=False)

    @classmethod
    def open(cls, data_dir: str | Path | None = None) -> "Release":
        return cls(resolve(data_dir))

    @cached_property
    def ledger(self) -> pd.DataFrame:
        """One row per report-day: record_id, source, operator_code, year, p_npt_d3mini, p_npt_distilled_lr."""
        return pd.read_parquet(self.root / "ledger_v1.parquet")

    @cached_property
    def cause_sample(self) -> pd.DataFrame:
        """Random sample of 10,000 ledger records read by Gemini Decision 1: p_npt_gemini, cause_gemini."""
        return pd.read_parquet(self.root / "cause_sample_v1.parquet")

    @cached_property
    def benchmark(self) -> pd.DataFrame:
        """The 800-unit benchmark with gold labels (annotator A1) on the 524 labeled units."""
        return pd.read_parquet(self.root / "benchmark_v1.parquet")

    @cached_property
    def second_annotator(self) -> pd.DataFrame:
        """Independent labels (annotator A2) on 61 overlap units."""
        return pd.read_parquet(self.root / "benchmark_v1_second_annotator.parquet")

    @cached_property
    def calibration(self) -> dict:
        """Frozen calibrators and pre-registered selections (fitted on the dev split only)."""
        return json.loads((self.root / "calibration_v1.json").read_text(encoding="utf-8"))

    def systems(self) -> list[str]:
        """Names of every system with released predictions, e.g. 'd3mini' or 'phase7b/distill_consensus_n20000'."""
        base = self.root / "predictions"
        return sorted(p.relative_to(base).with_suffix("").as_posix() for p in base.rglob("*.parquet"))

    def predictions(self, system: str) -> pd.DataFrame:
        """A system's raw outputs on all 800 benchmark units, indexed by unit."""
        if system not in self._preds:
            self._preds[system] = pd.read_parquet(self.root / "predictions" / f"{system}.parquet").set_index("unit")
        return self._preds[system]

    def calibrator(self, system: str) -> dict | None:
        """The frozen calibrator for a system, or None if the paper used its probabilities as-is."""
        return self.calibration["systems"].get(system)
