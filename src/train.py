"""Freeze the method and save it.  Run:  python -m src.train"""
from pathlib import Path

import joblib
import numpy as np

from src.calibrate import source_data
from src.evaluate import readings
from src.flags import fit_limits
from src.load_data import TARGETS, load_dataset
from src.models import choose_components, fit_pls, predict
from src.transfer import PREPROCESSING, fit_bias, select_standards

MODEL_PATH = Path("models/model.joblib")
CORRECTED_SCANNERS = [41, 74]


def train(data_dir="data") -> dict:
    meta, X, grid = load_dataset(data_dir)
    info, means = readings(*source_data(data_dir))
    groups = info["sample_id"].to_numpy()
    labeled_ids = sorted({int(s) for s in groups})
    standards = select_standards(info, means, labeled_ids)  # source data only

    bundle = {"wavenumbers": grid, "standards": standards,
              "blind_ids": sorted({int(s) for s in meta.loc[~meta["labeled"], "sample_id"]}),
              "targets": {}}
    for target in TARGETS:
        prepare = PREPROCESSING[target]
        y = info[target].to_numpy(dtype=float)
        Z = prepare(means)
        k = choose_components(Z, y, groups)
        model = fit_pls(Z, y, k)

        bias = {}
        for scanner in CORRECTED_SCANNERS:
            # only the 6 standards of this scanner are read
            keep = ((meta["scanner_id"] == scanner) & meta["sample_id"].isin(standards)).to_numpy()
            spectra = np.array([X[keep & (meta["sample_id"] == s).to_numpy()].mean(axis=0)
                                for s in standards])
            truth = np.array([info.loc[info["sample_id"] == s, target].iloc[0] for s in standards])
            bias[scanner] = fit_bias(predict(model, prepare(spectra)), truth)

        bundle["targets"][target] = {
            "preprocessing": prepare.__name__, "components": k, "model": model, "bias": bias,
            "limits": fit_limits(model, Z, y, info["repeat_rms"].to_numpy())}
    return bundle


def main():
    bundle = train()
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print("standards:", bundle["standards"])
    for target, part in bundle["targets"].items():
        bias = {s: round(b, 3) for s, b in part["bias"].items()}
        print(f"{target}: {part['preprocessing']}, {part['components']} components, bias {bias}")
    print("saved", MODEL_PATH)


if __name__ == "__main__":
    main()
