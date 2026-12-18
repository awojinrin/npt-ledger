# npt-ledger

Companion code for:

> Ibrahim, B., and Awojinrin, G. *A Cross-Operator Nonproductive-Time Ledger From 835,000 Public Drilling
> Report-Days: Zero-Shot Decision Models Versus Classical Machine Learning.* Submitted to SPE Drilling & Completion.

The data (ledger, benchmark, model outputs) are archived separately on Zenodo: **https://doi.org/10.5281/zenodo.25394033**.

This repository lets you:

1. **Reproduce the paper's tables** from the released data, with the same resampling seed, so p values and
   intervals match exactly.
2. **Score a new model** on the 524-entry expert-labeled benchmark, using the paper's evaluation sets and
   metrics.
3. **Aggregate the ledger** by source, operator group and year.
4. **Split BSEE weekly well-activity remarks into daily entries**, the unit of analysis in the ledger.

It does not rerun the language models or rebuild the ledger from raw reports. That pipeline needs several GPU-days
and model-specific environments; its outputs are in the data release.

## Install

Python 3.10 or later.

```
pip install -e .
```

Download the data release from Zenodo and unzip it, then point to it:

```
export NPT_LEDGER_DATA=/path/to/npt-ledger-data      # or pass --data to each script
```

## Reproduce the paper

```
python scripts/reproduce_paper.py --out results
```

This prints and writes the confirmatory comparisons (Table 3), the cascade routing result, detection metrics
for every system (Fig. 1), and the ledger by source, operator group and year (Table 5, Figs. 4 and 5). It takes
about a minute; `--quick` cuts the bootstrap to 500 resamples.

## Score your own model

Run your model on the benchmark texts (`benchmark_v1.parquet`, column `text`, with `context` giving the date
and activity type) and save a CSV with columns `unit` and `p_npt`, plus `pred_category` if it predicts causes:

```
python scripts/score_model.py my_predictions.csv --calibrate
```

`--calibrate` fits a Platt calibrator on the dev split only, as in the paper. Please report test-split results
once, without tuning on them; the paper's own test read was run once under a pre-registered plan.

## Tests

```
pip install -e ".[test]"
pytest                                 # unit tests
NPT_LEDGER_DATA=/path/to/data pytest   # plus checks that the release reproduces the paper's numbers
```

## Package layout

| Module | Contents |
|---|---|
| `npt_ledger.data` | `Release`: loads the ledger, benchmark, predictions and frozen calibrators |
| `npt_ledger.evaluate` | evaluation sets, per-system scoring, the confirmatory comparisons, the cascade |
| `npt_ledger.metrics` | AUROC, expected calibration error, Brier score, Wilson interval, confidence routing |
| `npt_ledger.stats` | paired bootstrap and Holm correction |
| `npt_ledger.calibration` | temperature and Platt scaling (apply and fit) |
| `npt_ledger.ledger` | NPT share by source, operator group and year |
| `npt_ledger.bsee` | splitting BSEE weekly remarks into report-days |

## Licence

Code: MIT (see `LICENSE`). Data: see the data release.

## Citation

If you use the code or the data, please cite the paper and the Zenodo record (see `CITATION.cff`).
