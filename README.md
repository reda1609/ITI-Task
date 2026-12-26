# NIR calibration and transfer across scanners

Predict **TLC/SUM** and **Starch/SUM** from near-infrared reflectance spectra, and decide whether an
existing calibration can be used on a new scanner unchanged, needs correction, or needs more samples.

> **Status:** data audit complete. No model has been fitted and there is no recommendation yet.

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

```bash
python -m src.audit      # tables and figures in outputs/
python -m src.report     # report.html (works offline)
python -m pytest -q
```

## Project layout

```text
data/                    input files
src/load_data.py         parsing, validation, join with references
src/audit.py             audit tables and figures
src/report.py            HTML report
tests/test_load_data.py  parsing and data integrity tests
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

## Roadmap

- [x] Loader, audit, tests
- [ ] Grouped cross-validation, mean and PLS baselines, one alternative, leakage demonstration
- [ ] Transfer to scanner 41, leave-one-standard-out
- [ ] Metrics, bootstrap interval, failure analysis, deployment criteria
- [ ] Saved models, inference, `predictions.csv`, full report

## AI use

Claude (Anthropic) was used to explain the task and to write the loader, audit, report and tests.

One suggestion checked: the first loader assumed the workbook was named `Reference_values.xlsx`.
Running it raised `FileNotFoundError`, so it was changed to find the single `.xlsx` file in `data/`.
