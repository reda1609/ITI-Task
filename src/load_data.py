"""Load the scanner CSVs and the reference workbook into one clean dataset."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

N_CHANNELS = 257
TARGETS = ["TLC/SUM", "Starch/SUM"]
SOURCE_SCANNERS = [3, 4, 11, 22, 52]
MAX_GRID_SHIFT = 0.1  # cm^-1, under 1% of the ~13.6 cm^-1 channel spacing


def scanner_id_from_name(path):
    """'scannerr_52.csv' -> 52. Only the number at the end of the name matters."""
    match = re.search(r"(\d+)\.csv$", Path(path).name)
    if match is None:
        raise ValueError(f"No scanner ID at the end of filename: {path}")
    return int(match.group(1))


def decode_reading_id(reading_id):
    """303 -> (sample 30, repeat 3)."""
    return divmod(int(reading_id), 10)


def read_scanner(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (reading_ids, wavenumbers, spectra) for one scanner file."""
    df = pd.read_csv(path, index_col=0)
    # Some files end every line with a comma, which creates a column with a blank name.
    df = df[[c for c in df.columns if str(c).strip() and not str(c).startswith("Unnamed")]]

    if df.shape[1] != N_CHANNELS:
        raise ValueError(f"{path}: expected {N_CHANNELS} channels, found {df.shape[1]}")
    wavenumbers = df.columns.astype(float).to_numpy()
    spectra = np.asarray(df.apply(pd.to_numeric, errors="coerce"), dtype=float)
    if not np.isfinite(spectra).all():
        raise ValueError(f"{path}: missing or non-numeric reflectance values")
    if df.index.duplicated().any():
        raise ValueError(f"{path}: duplicate reading IDs")
    return df.index.to_numpy(dtype=int), wavenumbers, spectra


def find_reference_file(data_dir):
    """Return the one Excel file in data_dir, whatever its exact name is."""
    files = [p for p in Path(data_dir).iterdir()
             if p.suffix.lower() == ".xlsx" and not p.name.startswith("~$")]
    if len(files) != 1:
        found = sorted(p.name for p in Path(data_dir).iterdir())
        raise FileNotFoundError(f"Expected one .xlsx file in {data_dir}, found: {found}")
    return files[0]


def load_references(path):
    ref = pd.read_excel(path).rename(columns={"Sample ID": "sample_id"})
    if ref.duplicated(subset="sample_id").any():
        raise ValueError("Duplicate sample IDs in the reference workbook")
    if np.isnan(ref[TARGETS].to_numpy(dtype=float)).any():
        raise ValueError("Missing reference values")
    return ref[["sample_id"] + TARGETS]


def load_dataset(data_dir="data") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (meta, X, wavenumbers). Row i of meta describes row i of X."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.csv"), key=scanner_id_from_name)
    if not files:
        raise FileNotFoundError(f"No CSV files in {data_dir.resolve()}")

    metas, spectra, grids = [], [], {}
    for path in files:
        scanner = scanner_id_from_name(path)
        if scanner in grids:
            raise ValueError(f"Two files for scanner {scanner}")
        ids, grids[scanner], X = read_scanner(path)
        decoded = [decode_reading_id(i) for i in ids]
        metas.append(pd.DataFrame({
            "scanner_id": scanner,
            "reading_id": ids,
            "sample_id": [s for s, _ in decoded],
            "repeat": [r for _, r in decoded],
        }))
        spectra.append(X)

    # Align by channel position, after checking the grids really are the same.
    reference_grid = grids[min(grids)]
    for scanner, grid in grids.items():
        shift = np.abs(grid - reference_grid).max()
        if shift > MAX_GRID_SHIFT:
            raise ValueError(f"Scanner {scanner}: grid differs by {shift:.3f} cm^-1")

    meta = pd.concat(metas, ignore_index=True)
    ref = load_references(find_reference_file(data_dir))
    meta = meta.merge(ref, on="sample_id", how="left", validate="many_to_one")
    meta["labeled"] = meta[TARGETS[0]].notna()
    return meta, np.vstack(spectra), reference_grid
