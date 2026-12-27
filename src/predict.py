"""Inference from the saved model; needs no reference values.  Run:  python -m src.predict"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.flags import reasons, repeat_rms
from src.load_data import (MAX_GRID_SHIFT, N_CHANNELS, decode_reading_id, read_scanner,
                           scanner_id_from_name)
from src.models import identity, predict, snv

PREPARE = {"snv": snv, "identity": identity}
# the method was never validated on this device, so every row needs a check
UNVALIDATED_SCANNERS = [74]


def predict_sample(scans, scanner_id, bundle) -> dict:
    """Predict both targets from the 3 scans of ONE sample on ONE scanner."""
    scans = np.asarray(scans, dtype=float)
    if scans.ndim != 2 or scans.shape != (3, N_CHANNELS):
        raise ValueError(f"expected 3 scans x {N_CHANNELS} channels, got {scans.shape}")
    if not np.isfinite(scans).all():
        raise ValueError("missing or non-numeric channel in input scans")

    mean = scans.mean(axis=0, keepdims=True)
    result, review = {}, scanner_id in UNVALIDATED_SCANNERS
    for target, part in bundle["targets"].items():
        z = PREPARE[part["preprocessing"]](mean)
        raw = float(predict(part["model"], z)[0])
        value = raw - part["bias"].get(scanner_id, 0.0)  # source scanners: no correction
        fired = reasons(part["model"], z[0], value, repeat_rms(scans), part["limits"])
        result[target] = value
        review = review or bool(fired)
    return result | {"review": int(review)}


def predict_folder(data_dir, bundle) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(data_dir).glob("*.csv"), key=scanner_id_from_name):
        scanner = scanner_id_from_name(path)
        ids, grid, X = read_scanner(path)
        if np.abs(grid - bundle["wavenumbers"]).max() > MAX_GRID_SHIFT:
            raise ValueError(f"{path}: wavenumber grid does not match the model")
        samples = np.array([decode_reading_id(i)[0] for i in ids])
        for sample in bundle["blind_ids"]:
            result = predict_sample(X[samples == sample], scanner, bundle)
            rows.append({"scanner_id": scanner, "sample_id": sample} | result)
    return pd.DataFrame(rows, columns=["scanner_id", "sample_id", "TLC/SUM", "Starch/SUM", "review"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", default="models/model.joblib", help="only load files you trust")
    parser.add_argument("--out", default="predictions.csv")
    args = parser.parse_args()

    table = predict_folder(args.data, joblib.load(args.model))
    table.to_csv(args.out, index=False, float_format="%.4f")
    print(f"wrote {len(table)} rows to {args.out}; flagged: {int(np.sum(table['review'].to_numpy()))}")


if __name__ == "__main__":
    main()
