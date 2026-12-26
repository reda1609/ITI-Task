"""Day 3: move the source calibration to scanner 41.  Run:  python -m src.transfer"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate import average_repeats, outer_folds, score, source_data
from src.load_data import TARGETS, load_dataset
from src.models import choose_components, fit_pls, identity, predict, snv

OUT = Path("outputs")
TARGET_SCANNER = 41
REFERENCE_SCANNER = 3
N_STANDARDS = 6
# decided on Day 2
PREPROCESSING = {TARGETS[0]: snv, TARGETS[1]: identity}


def kennard_stone(X, n) -> list[int]:
    """Row numbers of n spectra that are spread out as widely as possible."""
    X = np.asarray(X, dtype=float)
    distance = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    first, second = np.unravel_index(distance.argmax(), distance.shape)
    chosen = [int(first), int(second)]
    while len(chosen) < n:
        nearest = distance[:, chosen].min(axis=1)  # distance to closest chosen one
        nearest[chosen] = -1.0
        chosen.append(int(nearest.argmax()))
    return chosen


def select_standards(info, X, train_ids, n=N_STANDARDS) -> list[int]:
    """Choose standards from training samples, using source spectra only."""
    ids = np.array(sorted(train_ids))
    sample_of_row = info["sample_id"].to_numpy()
    means = np.array([X[sample_of_row == s].mean(axis=0) for s in ids])
    return [int(ids[i]) for i in kennard_stone(snv(means), n)]


def fit_bias(prediction, reference) -> float:
    """Average signed error on the standards."""
    return float(np.mean(np.asarray(prediction) - np.asarray(reference)))


def scanner_data(scanner) -> tuple[pd.DataFrame, np.ndarray]:
    """Labeled samples of one scanner, repeats averaged, indexed by sample ID."""
    meta, X, _ = load_dataset("data")
    keep = (meta["labeled"] & (meta["scanner_id"] == scanner)).to_numpy()
    rows = pd.DataFrame(meta.loc[keep]).reset_index(drop=True)
    info, spectra = average_repeats(rows, X[keep])
    return info.set_index("sample_id"), spectra


def run():
    info, X = average_repeats(*source_data())
    info_new, X_new = scanner_data(TARGET_SCANNER)
    info_ref, X_ref = scanner_data(REFERENCE_SCANNER)
    groups = info["sample_id"].to_numpy()

    predictions, loo, standards_used = [], [], []
    for fold, held_out in enumerate(outer_folds(info), start=1):
        train = ~np.isin(groups, held_out)
        standards = select_standards(info[train], X[train], set(groups[train]))
        assert not set(standards) & set(held_out.tolist())
        standards_used.append({"fold": fold, "standards": " ".join(map(str, standards)),
                               "held_out": " ".join(map(str, held_out))})
        # positions of samples inside the single-scanner tables
        test_rows = info_new.index.get_indexer(held_out)
        std_rows = info_new.index.get_indexer(standards)

        for target in TARGETS:
            prepare = PREPROCESSING[target]
            y = info[target].to_numpy(dtype=float)
            Z = prepare(X)
            k = choose_components(Z[train], y[train], groups[train])
            model = fit_pls(Z[train], y[train], k)  # frozen from here on

            y_new = info_new[target].to_numpy(dtype=float)
            on_ref = predict(model, prepare(X_ref[test_rows]))
            on_new = predict(model, prepare(X_new[test_rows]))
            on_std = predict(model, prepare(X_new[std_rows]))
            bias = fit_bias(on_std, y_new[std_rows])

            for method, values in [("scanner 3", on_ref),
                                   ("scanner 41 unchanged", on_new),
                                   ("scanner 41 bias corrected", on_new - bias)]:
                predictions.append(pd.DataFrame({
                    "fold": fold, "target": target, "method": method,
                    "sample_id": held_out, "reference": y_new[test_rows],
                    "prediction": values}))

            # leave one standard out: same model, refit only the correction
            truth = y_new[test_rows]
            for i, dropped in enumerate(standards):
                keep = np.arange(len(standards)) != i
                new_bias = fit_bias(on_std[keep], y_new[std_rows][keep])
                loo.append({
                    "fold": fold, "target": target, "dropped_sample": dropped,
                    "bias_all": bias, "bias_without": new_bias,
                    "mae_unchanged": np.abs(on_new - truth).mean(),
                    "mae_all": np.abs(on_new - bias - truth).mean(),
                    "mae_without": np.abs(on_new - new_bias - truth).mean()})

    return (pd.concat(predictions, ignore_index=True), pd.DataFrame(loo),
            pd.DataFrame(standards_used))


def summarise_loo(loo) -> pd.DataFrame:
    """Does removing a standard change whether the correction helps?"""
    rows = []
    for target, g in loo.groupby("target", sort=False):
        shift = g["bias_without"] - g["bias_all"]
        # ignore gains that are only floating-point noise (exact ties happen with 4 samples)
        helps_all = g["mae_unchanged"] - g["mae_all"] > 1e-6
        helps_without = g["mae_unchanged"] - g["mae_without"] > 1e-6
        rows.append({"target": target,
                     "max_abs_bias_change": shift.abs().max(),
                     "max_mae_change": (g["mae_without"] - g["mae_all"]).abs().max(),
                     "verdict_flips": int((helps_all != helps_without).sum()),
                     "removals": len(g)})
    return pd.DataFrame(rows).round(3)


def main():
    OUT.mkdir(exist_ok=True)
    predictions, loo, standards = run()
    tables = {
        "transfer_standards": standards,
        "transfer_predictions": predictions,
        "transfer_summary": score(predictions, ["target", "method"]),
        "transfer_loo": loo.round(3),
        "transfer_loo_summary": summarise_loo(loo),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    for name in ["transfer_standards", "transfer_summary", "transfer_loo_summary"]:
        print(f"\n--- {name} ---\n{tables[name].to_string(index=False)}")
    print("\nbias per fold:")
    print(loo.drop_duplicates(["fold", "target"]).pivot(
        index="target", columns="fold", values="bias_all").round(2).to_string())


if __name__ == "__main__":
    main()
