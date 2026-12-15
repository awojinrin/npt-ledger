"""Companion code for the cross-operator drilling NPT ledger.

Modules:
    data         load the released files (ledger, benchmark, model predictions, calibrators)
    calibration  apply and fit one- and two-parameter probability calibrators
    metrics      AUROC, ECE, Brier score, Wilson intervals, confidence routing
    stats        paired bootstrap comparisons and Holm correction
    evaluate     score a system on the benchmark exactly as in the paper
    ledger       aggregate the ledger by source, operator and year
    bsee         split BSEE weekly well-activity remarks into daily entries
"""

__version__ = "1.0.0"
