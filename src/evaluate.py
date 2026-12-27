"""Day 4: uncertainty, flag rate, failure trace, criteria.  Run:  python -m src.evaluate"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate import cross_validate, outer_folds, score, source_data
from src.flags import fit_limits, reasons, repeat_rms
from src.load_data import SOURCE_SCANNERS, TARGETS, load_dataset
from src.models import choose_components, fit_pls, predict
from src.transfer import PREPROCESSING, run

OUT = Path("outputs")
N_BOOTSTRAP = 10_000
TRACE_SCANNERS = SOURCE_SCANNERS + [41]  # scanner 74 stays untouched


def readings(meta, X) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per (sample, scanner): mean spectrum and repeat disagreement."""
    rows, means = [], []
    for (sample, scanner), g in meta.groupby(["sample_id", "scanner_id"]):
        scans = X[g.index]
        rows.append({"sample_id": sample, "scanner_id": scanner,
                     "repeat_rms": repeat_rms(scans)} | {t: g[t].iloc[0] for t in TARGETS})
        means.append(scans.mean(axis=0))
    return pd.DataFrame(rows), np.array(means)


def bootstrap_interval(predictions, seed=0) -> pd.DataFrame:
    """95% interval for corrected MAE minus unchanged MAE on scanner 41."""
    rng = np.random.default_rng(seed)
    rows = []
    for target, g in predictions.groupby("target", sort=False):
        error = g.assign(error=(g["prediction"] - g["reference"]).abs())
        wide = error.pivot(index="sample_id", columns="method", values="error")
        delta = (wide["scanner 41 bias corrected"] - wide["scanner 41 unchanged"]).to_numpy()
        # resample sample IDs, each keeping its pair of errors
        draws = rng.integers(0, len(delta), size=(N_BOOTSTRAP, len(delta)))
        low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        rows.append({"target": target, "mae_difference": delta.mean(),
                     "low": low, "high": high})
    return pd.DataFrame(rows).round(3)


def trace_folds(info, X) -> pd.DataFrame:
    """For every held-out sample: prediction, error and flags on each scanner."""
    groups = info["sample_id"].to_numpy()
    source = info["scanner_id"].isin(SOURCE_SCANNERS).to_numpy()
    rows = []
    for fold, held_out in enumerate(outer_folds(info[source]), start=1):
        test = np.isin(groups, held_out)
        train = ~test & source
        for target in TARGETS:
            Z = PREPROCESSING[target](X)
            y = info[target].to_numpy(dtype=float)
            k = choose_components(Z[train], y[train], groups[train])
            model = fit_pls(Z[train], y[train], k)
            limits = fit_limits(model, Z[train], y[train],
                                info.loc[train, "repeat_rms"].to_numpy())
            for i in np.flatnonzero(test):
                value = float(predict(model, Z[i:i + 1])[0])
                fired = reasons(model, Z[i], value, info["repeat_rms"].iloc[i], limits)
                rows.append({"fold": fold, "target": target,
                             "sample_id": int(groups[i]),
                             "scanner_id": int(info["scanner_id"].iloc[i]),
                             "reference": y[i], "prediction": value, "error": value - y[i],
                             "repeat_rms": info["repeat_rms"].iloc[i],
                             "flags": " ".join(fired)})
    return pd.DataFrame(rows)


def flag_rates(trace) -> pd.DataFrame:
    table = trace.assign(
        group=np.where(trace["scanner_id"] == 41, "scanner 41", "source"),
        flagged=trace["flags"] != "",
        large=trace["error"].abs() > 2 * trace["error"].abs().groupby(trace["target"]).transform("median"))
    rows = []
    for (target, group), g in table.groupby(["target", "group"]):
        rows.append({"target": target, "scanners": group, "readings": len(g),
                     "flagged": int(g["flagged"].sum()),
                     "flagged_percent": 100 * g["flagged"].mean(),
                     "large_errors": int(g["large"].sum()),
                     "large_errors_flagged": int((g["large"] & g["flagged"]).sum())}
                    | {rule: int(g["flags"].str.split().apply(lambda f: rule in f).sum())
                       for rule in ["repeat", "q", "t2", "range"]})
    return pd.DataFrame(rows).round(1)


def criteria(predictions, loo_predictions, source_summary) -> pd.DataFrame:
    """Deployment rules proposed on Day 1, before any model was fitted."""
    rows = []
    for target in TARGETS:
        s = source_summary[source_summary["target"] == target].set_index("method")
        chosen = "SNV+PLS" if PREPROCESSING[target].__name__ == "snv" else "PLS"
        limit_rmsep = 1.2 * s.loc[chosen, "RMSEP"]
        limit_bias = 0.5 * s.loc[chosen, "RMSEP"]

        def passes(g):
            error = (g["prediction"] - g["reference"]).to_numpy()
            rmsep = np.sqrt((error ** 2).mean())
            return (rmsep <= limit_rmsep and abs(error.mean()) <= limit_bias
                    and rmsep < s.loc["Mean", "RMSEP"])

        for method in ["scanner 41 unchanged", "scanner 41 bias corrected"]:
            g = predictions[(predictions["target"] == target) & (predictions["method"] == method)]
            error = g["prediction"] - g["reference"]
            row = {"target": target, "method": method,
                   "RMSEP": np.sqrt((error ** 2).mean()), "RMSEP_limit": limit_rmsep,
                   "abs_bias": abs(error.mean()), "bias_limit": limit_bias,
                   "passes": passes(g)}
            if method.endswith("corrected"):
                # redo the check after dropping each standard in each fold
                failed = sum(not passes(v) for _, v in loo_predictions[
                    loo_predictions["target"] == target].groupby(["fold", "dropped"]))
                row["removals_that_fail"] = failed
            rows.append(row)
    return pd.DataFrame(rows).round(3)


def leave_one_out_predictions(predictions, loo) -> pd.DataFrame:
    """Pooled 24-sample predictions for each (fold, dropped standard)."""
    base = predictions[predictions["method"] == "scanner 41 bias corrected"]
    tables = []
    for r in loo.itertuples():
        g = base[base["target"] == r.target].copy()
        g.loc[g["fold"] == r.fold, "prediction"] += r.bias_all - r.bias_without
        tables.append(g.assign(dropped=r.dropped_sample, fold=r.fold))
    return pd.concat(tables, ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    meta, X, _ = load_dataset("data")
    keep = (meta["labeled"] & meta["scanner_id"].isin(TRACE_SCANNERS)).to_numpy()
    info, spectra = readings(pd.DataFrame(meta.loc[keep]).reset_index(drop=True), X[keep])

    predictions, loo, _ = run()
    source_meta, source_X = source_data()
    source_info, source_means = readings(source_meta, source_X)
    source_summary = score(cross_validate(source_info, source_means)[0], ["target", "method"])

    trace = trace_folds(info, spectra)
    # trace the sample with the largest average source error, per target
    worst = []
    for target in TARGETS:
        rows = ((trace["target"] == target) & (trace["scanner_id"] != 41)).to_numpy()
        ids = trace["sample_id"].to_numpy(dtype=int)[rows]
        absolute = np.abs(trace["error"].to_numpy(dtype=float)[rows])
        samples = np.unique(ids)
        mean_error = [absolute[ids == i].mean() for i in samples]
        worst.append(int(samples[int(np.argmax(mean_error))]))
    failure = pd.concat([trace[(trace["target"] == t) & (trace["sample_id"] == s)]
                         for t, s in zip(TARGETS, worst)])

    tables = {
        "bootstrap": bootstrap_interval(predictions),
        "trace": trace.round(3),
        "flag_rates": flag_rates(trace),
        "failure": failure.round(3),
        "criteria": criteria(predictions, leave_one_out_predictions(predictions, loo),
                             source_summary),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    for name in ["bootstrap", "criteria", "flag_rates", "failure"]:
        print(f"\n--- {name} ---\n{tables[name].to_string(index=False)}")


if __name__ == "__main__":
    main()
