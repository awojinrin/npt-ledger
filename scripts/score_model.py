"""Score a new model on the benchmark, the same way the paper scored its fifteen systems.

    python scripts/score_model.py my_predictions.csv --data PATH/TO/RELEASE [--calibrate]

The predictions file (CSV or Parquet) needs a `unit` column and a `p_npt` column (probability that the entry
records nonproductive time). An optional `pred_category` column, using the category names in taxonomy.yaml,
is scored for cause.

--calibrate fits a Platt calibrator on the dev split only, then applies it, as the paper did. Without it,
calibration metrics use your probabilities as they are. Never tune on the test split: the paper scored it once.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from npt_ledger import calibration, evaluate
from npt_ledger.data import Release


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("--data", help="release data folder (default: $NPT_LEDGER_DATA)")
    ap.add_argument("--calibrate", action="store_true", help="fit a Platt calibrator on the dev split")
    args = ap.parse_args()
    rel = Release.open(args.data)
    read = pd.read_parquet if args.predictions.endswith(".parquet") else pd.read_csv
    preds = read(args.predictions).set_index("unit")
    missing = set(rel.benchmark.unit) - set(preds.index)
    if missing:
        print(f"note: {len(missing)} of {len(rel.benchmark)} benchmark units have no prediction; they are skipped")

    spec = None
    if args.calibrate:
        dev = evaluate.detection_set(rel.benchmark, "dev").join(preds["p_npt"], on="unit").dropna(subset=["p_npt"])
        spec = calibration.fit_platt(dev["p_npt"].to_numpy(float), dev["y"].to_numpy())
        print(f"Platt calibrator fitted on {len(dev)} dev units: {spec['params']}")

    report = {"test": evaluate.score(evaluate.detection_set(rel.benchmark), preds, spec),
              "heldout_operator": evaluate.score(evaluate.detection_set(rel.benchmark, "heldout_operator"), preds, spec)}
    if "pred_category" in preds.columns:
        report["cause_test"] = evaluate.score_causes(evaluate.cause_set(rel.benchmark), preds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
