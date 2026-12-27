# NIR calibration and transfer across scanners

Predict **TLC/SUM** and **Starch/SUM** from near-infrared reflectance spectra, and decide whether an
existing calibration can be used on a new scanner unchanged, needs correction, or needs more samples.

> **Recommendation:** do not deploy to scanner 74 yet; measure more reference samples on it first.
> On scanner 41 both targets pass the deployment rules with bias correction.
> **Main limitation:** 24 samples, one rehearsal scanner, and no validation on scanner 74.

## Data

| Item | Value |
|---|---|
| Samples | 30 (24 labeled, 6 blind: 2, 4, 13, 18, 21, 27) |
| Scanners | 7 |
| Repeats | 3 per sample per scanner |
| Scans | 630 (504 labeled, 126 set aside) |
| Channels | 257, about 3922 to 7407 cm⁻¹ |

| Scanners | Role |
|---|---|
| 3, 4, 11, 22, 52 | Source: build and validate the calibration |
| 41 | Transfer testing |
| 74 | Final prediction, no tuning |

Up to 6 labeled samples may be used as standards to correct the model for a new scanner.

A reading ID encodes sample and repeat: `303` is sample 30, repeat 3.

## Setup

Needs Python 3.12 or newer. Put the 7 scanner CSVs and the reference workbook (one `.xlsx` file) in `data/`.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce

`python -m src.run_all` runs every step. See `Instructions.md` for inference and tracing.

```bash
python -m src.audit      # tables and figures in outputs/
python -m src.calibrate  # validation, leakage check
python -m src.transfer   # correction on scanner 41
python -m src.evaluate   # bootstrap, flags, failure, criteria
python -m src.train      # models/model.joblib
python -m src.predict    # predictions.csv
python -m src.report     # report.html (works offline)
python -m pytest -q
```

## Project layout

```text
data/                    input files
src/load_data.py         parsing, validation, join with references
src/audit.py             audit tables and figures
src/splits.py            grouped folds
src/models.py            SNV, PLS, component selection
src/calibrate.py         nested CV and leakage check
src/transfer.py          standards, bias correction, leave-one-out
src/flags.py             review rules
src/evaluate.py          bootstrap, failure trace, criteria
src/train.py             freeze and save the model
src/predict.py           inference without reference values
src/report.py            interactive HTML report
src/run_all.py           runs every step
src/trace.py             trace one prediction
tests/                   parsing, data, split and SNV tests
```

## Audit findings

- No missing, duplicate or non-numeric readings. Each scanner has 72 labeled and 18 set-aside scans.
- Some reflectance values exceed 100%. They are kept: reflectance is relative to a reference standard.
- Scanner 11 differs most from scanner 3 among the source scanners.
- The largest disagreement between repeats is sample 15 on scanner 74. It is kept for review.

## Processing decisions

- Scanner ID is the number at the end of the filename.
- Channels are matched by position after checking that wavenumber grids agree within 0.1 cm⁻¹.
- Columns with blank names (from trailing commas) are dropped. A wrong channel count raises an error.
- No scans are excluded.

## Calibration results (source scanners, 24 samples)

Nested grouped CV: 6 outer folds of 4 samples; components chosen inside each training set.
Model input is the mean of 3 scans per sample and scanner.

| Target | Mean baseline | PLS | SNV + PLS |
|---|---|---|---|
| TLC/SUM RMSEP | 15.42 | 6.11 | **5.03** |
| Starch/SUM RMSEP | 13.60 | **4.92** | 5.65 |

Over 10 fold assignments SNV was better for TLC/SUM in 10 of 10 (median 4.92 vs 5.66).
For Starch/SUM it was better in 6 of 10 (median 5.40 vs 5.37), which is no clear difference.
Provisional choice: SNV + PLS for TLC/SUM, plain PLS for Starch/SUM.

Leakage: a random scan split gives RMSEP 3.84 for both targets, against 5.80 (TLC/SUM)
and 4.76 (Starch/SUM) when split by sample.

## Transfer to scanner 41

Bias correction with 6 standards per fold, chosen by Kennard-Stone on source spectra.

| Target | Method | RMSEP | MAE | Bias |
|---|---|---|---|---|
| TLC/SUM | scanner 3 | 4.59 | 3.21 | -1.49 |
| TLC/SUM | 41 unchanged | 5.02 | 3.77 | -1.86 |
| TLC/SUM | 41 corrected | 4.62 | 3.51 | 0.16 |
| Starch/SUM | scanner 3 | 4.38 | 3.58 | -0.01 |
| Starch/SUM | 41 unchanged | 5.12 | 4.17 | -0.82 |
| Starch/SUM | 41 corrected | 5.12 | 4.16 | 0.74 |

The correction gives a modest gain for TLC/SUM and none for Starch/SUM.
By fold, the correction lowered MAE / tied / raised it in 3 / 2 / 1 folds for TLC/SUM and 2 / 2 / 2 for Starch/SUM.
Removing one standard changes whether it helps in 0 of 36 cases (TLC/SUM) and 4 of 36 (Starch/SUM).

## Decision

Rules, proposed before any model was fitted: corrected RMSEP at most 1.2 x source RMSEP, absolute bias at most
0.5 x source RMSEP, better than the training mean, and still passing when any standard is removed.

| Target | Scanner 41 RMSEP (limit) | 95% interval, corrected minus unchanged MAE |
|---|---|---|
| TLC/SUM | 4.62 (6.04) | -1.01 to 0.52 |
| Starch/SUM | 5.12 (5.90) | -0.70 to 0.69 |

Neither interval excludes zero, so a benefit from correction is not demonstrated. Bias correction was the
method chosen in advance and is kept. The relative limits should be replaced by a real tolerance from the user
of the model.

## Failure and flags

- Sample 11 (TLC/SUM) is under-predicted by 7 to 12 points on all six scanners tested. The error follows the sample.
  It is spectrally isolated from the other samples; its reference value should be re-measured.
- Sample 22 has the highest Starch/SUM reference, so it is outside the training range when held out.
- The flag rules fire on 28 to 58 percent of held-out readings and are only weakly selective.
- Blind sample 2 gets negative Starch/SUM on several scanners. These values are reported unclipped and flagged.
- 30 of 42 blind rows are flagged. All scanner 74 rows are flagged because the device is not validated.

## Roadmap

- [x] Loader, audit, tests
- [x] Grouped cross-validation, mean and PLS baselines, one alternative, leakage demonstration
- [x] Transfer to scanner 41, leave-one-standard-out
- [x] Metrics, bootstrap interval, failure analysis, deployment criteria
- [x] Saved models, inference, `predictions.csv`
- [x] Interactive report, `Instructions.md`

## AI use

Claude (Anthropic) was used to explain the task and to write the loader, audit, calibration, transfer, evaluation, inference, report and tests.

One suggestion checked: the first loader assumed the workbook was named `Reference_values.xlsx`.
Running it raised `FileNotFoundError`, so it was changed to find the single `.xlsx` file in `data/`.
