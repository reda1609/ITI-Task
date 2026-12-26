"""Day 1 audit. Run from the project root:  python -m src.audit"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.load_data import SOURCE_SCANNERS, load_dataset

OUT = Path("outputs")


def join_table(meta):
    """Per scanner: how many scans have labels and whether any reading is missing."""
    expected = {(s, r) for s in range(1, 31) for r in (1, 2, 3)}
    rows = []
    for scanner, g in meta.groupby("scanner_id"):
        found = set(zip(g["sample_id"], g["repeat"]))
        rows.append({
            "scanner_id": scanner,
            "scans": len(g),
            "labeled": int(g["labeled"].sum()),
            "set_aside": int((~g["labeled"]).sum()),
            "missing": len(expected - found),
            "unexpected": len(found - expected),
            "duplicates": int(g.duplicated(["sample_id", "repeat"]).sum()),
        })
    return pd.DataFrame(rows)


def value_table(meta, X):
    """Per scanner: reflectance range and values above 100%."""
    rows = []
    for scanner, g in meta.groupby("scanner_id"):
        x = X[g.index]
        rows.append({
            "scanner_id": scanner,
            "min": x.min(),
            "max": x.max(),
            "values_le_0": int((x <= 0).sum()),
            "values_gt_100": int((x > 100).sum()),
            "scans_gt_100": int((x > 100).any(axis=1).sum()),
        })
    return pd.DataFrame(rows).round(2)


def repeat_table(meta, X):
    """How much the 3 repeats disagree, per (scanner, sample)."""
    rows = []
    for (scanner, sample), g in meta.groupby(["scanner_id", "sample_id"]):
        x = X[g.index]
        distance = np.sqrt(((x - x.mean(axis=0)) ** 2).mean(axis=1))
        rows.append({
            "scanner_id": scanner,
            "sample_id": sample,
            "max_repeat_rms": distance.max(),
            "worst_repeat": int(g["repeat"].iloc[distance.argmax()]),
        })
    return pd.DataFrame(rows).sort_values("max_repeat_rms", ascending=False).round(3)


def scanner_table(meta, X, base=3):
    """Difference between each source scanner and scanner 3 on the same samples."""
    scanner_ids = meta["scanner_id"].to_numpy()
    sample_ids = meta["sample_id"].to_numpy()

    def sample_means(scanner) -> np.ndarray:
        """One averaged spectrum per sample, ordered by sample ID."""
        rows = scanner_ids == scanner
        return np.array([X[rows & (sample_ids == s)].mean(axis=0)
                         for s in np.unique(sample_ids[rows])])

    reference = sample_means(base)
    rows = []
    for scanner in SOURCE_SCANNERS:
        if scanner == base:
            continue
        diff = sample_means(scanner) - reference
        rms = np.sqrt((diff ** 2).mean(axis=1))
        rows.append({
            "scanner_id": scanner,
            "mean_offset": diff.mean(),
            "median_rms": np.median(rms),
            "max_rms": rms.max(),
        })
    return pd.DataFrame(rows).round(2)


def plot_repeats(meta, X, wavenumbers, sample=1, scanner=3):
    """Left: 3 repeats on one scanner. Right: the same sample on all source scanners."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for i, row in meta[(meta.sample_id == sample) & (meta.scanner_id == scanner)].iterrows():
        left.plot(wavenumbers, X[i], label=f"repeat {row['repeat']}")
    left.set_title(f"Sample {sample}, scanner {scanner}")

    for color, s in enumerate(SOURCE_SCANNERS):
        idx = meta.index[(meta.sample_id == sample) & (meta.scanner_id == s)]
        for n, i in enumerate(idx):
            right.plot(wavenumbers, X[i], color=f"C{color}", lw=0.8,
                       label=f"scanner {s}" if n == 0 else None)
    right.set_title(f"Sample {sample}, source scanners")

    for ax in (left, right):
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
        ax.legend()
    left.set_ylabel("Reflectance (%)")
    fig.tight_layout()
    fig.savefig(OUT / "repeats.png", dpi=150)
    plt.close(fig)


def plot_all_spectra(meta, X, wavenumbers):
    """One panel per source scanner, all scans, with the 100% line."""
    fig, axes = plt.subplots(1, len(SOURCE_SCANNERS), figsize=(18, 3.5), sharey=True)
    for ax, s in zip(axes, SOURCE_SCANNERS):
        ax.plot(wavenumbers, X[meta.scanner_id == s].T, lw=0.5, alpha=0.6)
        ax.axhline(100, color="black", ls="--", lw=1)
        ax.set_title(f"Scanner {s}")
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[0].set_ylabel("Reflectance (%)")
    fig.tight_layout()
    fig.savefig(OUT / "all_spectra.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    meta, X, wavenumbers = load_dataset("data")

    print(f"Scans: {len(meta)} | labeled: {meta.labeled.sum()} | set aside: {(~meta.labeled).sum()}")
    print("Blind sample IDs:", sorted(meta.loc[~meta.labeled, "sample_id"].unique().tolist()))

    tables = {
        "join": join_table(meta),
        "values": value_table(meta, X),
        "repeats": repeat_table(meta, X),
        "scanners": scanner_table(meta, X),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"audit_{name}.csv", index=False)
        print(f"\n--- {name} ---")
        print(table.head(10).to_string(index=False))

    plot_repeats(meta, X, wavenumbers)
    plot_all_spectra(meta, X, wavenumbers)
    print(f"\nSaved tables and figures to {OUT}/")


if __name__ == "__main__":
    main()
