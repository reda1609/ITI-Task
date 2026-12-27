# Instructions

Python 3.12 or newer. Put the 7 scanner CSVs and the reference `.xlsx` in `data/`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the analysis
```bash
python -m src.run_all
python -m pytest -q
```

## Inference from the saved model (no reference values needed)
```bash
python -m src.predict --data data --model models/model.joblib --out predictions.csv
```
Only load model files you trust.

## Trace one prediction
```bash
python -m src.trace --scanner 41 --sample 2
python -m src.trace --scanner 41 --sample 2 --offset 1
```

## AI use
Claude (Anthropic) was used to explain the task, write the code and draft the report and documentation.

One suggestion checked: the first loader assumed the workbook was named `Reference_values.xlsx`.
Running it raised `FileNotFoundError`, so it was changed to find the single `.xlsx` file in `data/`.
