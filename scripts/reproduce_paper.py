"""Reproduce the paper's tables from the released data.

    python scripts/reproduce_paper.py --data PATH/TO/RELEASE [--out results] [--quick]

Writes CSV files to --out and prints the headline numbers. --quick uses 500 bootstrap resamples instead of
10,000 (point estimates are unchanged; p values and intervals move slightly).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from npt_ledger import evaluate, ledger
from npt_ledger.data import Release


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="release data folder (default: $NPT_LEDGER_DATA)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--quick", action="store_true", help="500 bootstrap resamples instead of 10,000")
    args = ap.parse_args()
    rel = Release.open(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    b_conf, b_desc = (500, 500) if args.quick else (10_000, 2_000)

    conf = evaluate.confirmatory(rel, b_conf)
    conf.to_csv(out / "confirmatory.csv", index=False)
    print("Confirmatory comparisons (Table 3)")
    print(conf[["id", "a", "b", "metric", "n", "value_a", "value_b", "diff", "ci_lo", "ci_hi", "p_holm"]].to_string(index=False))

    casc = evaluate.cascade(rel)
    (out / "cascade.json").write_text(json.dumps(casc, indent=2), encoding="utf-8")
    print(f"\nCascade at 0.95: coverage {casc['coverage']:.1%}, error {casc['error']:.1%} {casc['error_wilson95']}")

    systems = evaluate.score_all(rel, b_desc)
    systems.to_csv(out / "systems.csv", index=False)
    main_systems = systems[~systems.system.str.contains("/")]
    print("\nDetection, test random stratum (Fig. 1)")
    print(main_systems[["system", "n", "auroc", "auroc_lo", "auroc_hi", "ece_cal", "coverage@0.95", "error@0.95"]].to_string(index=False))

    led = rel.ledger
    src, ops, yrs = ledger.by_source(led), ledger.by_operator(led), ledger.by_year(led)
    src.to_csv(out / "ledger_by_source.csv", index=False)
    ops.to_csv(out / "ledger_by_operator.csv", index=False)
    yrs.to_csv(out / "ledger_by_year.csv", index=False)
    print("\nLedger by source (Table 5)")
    print(src.to_string(index=False))
    print(f"\nGulf operators with >= 5,000 report-days: {len(ops)}, d3-mini share "
          f"{ops.npt_share_d3mini.min():.1%} to {ops.npt_share_d3mini.max():.1%}")
    print(f"\nWrote {sorted(p.name for p in out.iterdir())} to {out}/")


if __name__ == "__main__":
    main()
