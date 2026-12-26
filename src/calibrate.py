"""Day 2: baselines, SNV, and the leakage check.  Run:  python -m src.calibrate"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.load_data import SOURCE_SCANNERS, TARGETS, load_dataset
from src.models import choose_components, fit_pls, identity, predict, snv
from src.splits import make_folds

OUT = Path("outputs")
N_FOLDS = 6
LEAKAGE_COMPONENTS = 8  # fixed in advance, same model for both splits
METHODS = {"PLS": identity, "SNV+PLS": snv}


def source_data(data_dir="data") -> tuple[pd.DataFrame, np.ndarray]:
    """Labeled scans from the source scanners only (no 41, no 74, no blind samples)."""
    meta, X, _ = load_dataset(data_dir)
    keep = (meta["labeled"] & meta["scanner_id"].isin(SOURCE_SCANNERS)).to_numpy()
    return pd.DataFrame(meta.loc[keep]).reset_index(drop=True), X[keep]


def average_repeats(meta, X) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per (sample, scanner): the mean of its 3 reflectance scans."""
    keys = ["sample_id", "scanner_id"]
    spectra = pd.DataFrame(X).groupby([meta[k] for k in keys]).mean()
    info = meta.groupby(keys, as_index=False)[TARGETS].first()
    return info, np.asarray(spectra, dtype=float)


def outer_folds(info, seed=42) -> list[np.ndarray]:
    one = info.drop_duplicates(subset="sample_id")
    return make_folds(one["sample_id"].to_numpy(), one[TARGETS[0]].to_numpy(), N_FOLDS, seed)


def cross_validate(info, X, seed=42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested grouped CV. Returns held-out predictions and chosen component counts."""
    groups = info["sample_id"].to_numpy()
    predictions, components = [], []
    for fold, held_out in enumerate(outer_folds(info, seed), start=1):
        test = np.isin(groups, held_out)
        train = ~test
        assert set(groups[train]).isdisjoint(groups[test])
        for target in TARGETS:
            y = info[target].to_numpy(dtype=float)
            base = info.loc[test, ["sample_id", "scanner_id"]].assign(
                fold=fold, target=target, reference=y[test])
            # each sample counts once in the mean, although it has 5 rows
            mean = y[train].mean()
            predictions.append(base.assign(method="Mean", prediction=mean))
            for method, prepare in METHODS.items():
                Z = prepare(X)
                k = choose_components(Z[train], y[train], groups[train])
                model = fit_pls(Z[train], y[train], k)
                predictions.append(base.assign(method=method, prediction=predict(model, Z[test])))
                components.append({"fold": fold, "target": target, "method": method,
                                   "components": k})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(components)


def score(predictions, by) -> pd.DataFrame:
    """RMSEP, MAE and bias (prediction minus reference), in percentage points."""
    rows = []
    for key, g in predictions.groupby(by, sort=False):
        error = (g["prediction"] - g["reference"]).to_numpy(dtype=float)
        rows.append(dict(zip(by, key)) | {
            "RMSEP": np.sqrt((error ** 2).mean()),
            "MAE": np.abs(error).mean(),
            "bias": error.mean(),
            "n_samples": g["sample_id"].nunique(),
        })
    return pd.DataFrame(rows).sort_values(by).round(3)


def split_table(info) -> pd.DataFrame:
    everyone = set(info["sample_id"].tolist())
    rows = []
    for fold, held_out in enumerate(outer_folds(info), start=1):
        train = sorted(everyone - set(held_out.tolist()))
        rows.append({"fold": fold,
                     "validation_ids": " ".join(map(str, held_out)),
                     "training_ids": " ".join(map(str, train)),
                     "overlap": len(set(train) & set(held_out.tolist()))})
    return pd.DataFrame(rows)


def seed_check(info, X, n_seeds=10) -> pd.DataFrame:
    """Repeat the whole nested CV with different folds to see how stable RMSEP is."""
    runs = [score(cross_validate(info, X, seed)[0], ["target", "method"]).assign(seed=seed)
            for seed in range(n_seeds)]
    table = pd.concat(runs).groupby(["target", "method"])["RMSEP"].agg(["median", "min", "max"])
    return table.reset_index().round(3)


def leakage_check(meta, X, seed=42) -> pd.DataFrame:
    """Scan-level PLS with a random scan split (flawed) versus a grouped split."""
    groups = meta["sample_id"].to_numpy()
    random_fold = np.random.default_rng(seed).permutation(len(meta)) % N_FOLDS
    one = meta.drop_duplicates(subset="sample_id")
    grouped = make_folds(one["sample_id"].to_numpy(), one[TARGETS[0]].to_numpy(), N_FOLDS)
    splits = {
        "random scans (flawed)": [random_fold == f for f in range(N_FOLDS)],
        "grouped by sample": [np.isin(groups, held) for held in grouped],
    }
    rows = []
    for target in TARGETS:
        y = meta[target].to_numpy(dtype=float)
        for name, tests in splits.items():
            prediction = np.empty_like(y)
            shared = []
            for test in tests:
                model = fit_pls(X[~test], y[~test], LEAKAGE_COMPONENTS)
                prediction[test] = predict(model, X[test])
                shared.append(len(set(groups[test]) & set(groups[~test])))
            rows.append({"target": target, "split": name,
                         "mean_shared_ids_per_fold": np.mean(shared),
                         "RMSEP": np.sqrt(((prediction - y) ** 2).mean())})
    return pd.DataFrame(rows).round(3)


def main():
    OUT.mkdir(exist_ok=True)
    meta, scans = source_data()
    info, X = average_repeats(meta, scans)
    predictions, components = cross_validate(info, X)

    tables = {
        "splits": split_table(info),
        "cv_predictions": predictions,
        "cv_components": components,
        "cv_summary": score(predictions, ["target", "method"]),
        "cv_by_scanner": score(predictions, ["target", "method", "scanner_id"]),
        "leakage": leakage_check(meta, scans),
        "seed_check": seed_check(info, X),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    for name in ["splits", "cv_summary", "cv_by_scanner", "leakage", "seed_check"]:
        print(f"\n--- {name} ---\n{tables[name].to_string(index=False)}")
    print("\n--- components chosen per fold ---")
    print(components.pivot_table(index=["target", "method"], columns="fold",
                                 values="components").to_string())


if __name__ == "__main__":
    main()
