"""Trace one prediction from raw scans.  Example:  python -m src.trace --scanner 41 --sample 2 --offset 1"""
import argparse
from pathlib import Path

import joblib

from src.load_data import read_scanner, scanner_id_from_name
from src.predict import predict_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scanner", type=int, default=41)
    parser.add_argument("--sample", type=int, default=2)
    parser.add_argument("--offset", type=float, default=0.0, help="reflectance points added to the scans")
    args = parser.parse_args()

    bundle = joblib.load("models/model.joblib")
    path = next(p for p in Path("data").glob("*.csv") if scanner_id_from_name(p) == args.scanner)
    ids, _, X = read_scanner(path)
    rows = ids // 10 == args.sample
    scans = X[rows]
    print("file:", path, "| reading IDs:", ids[rows].tolist())
    print("scan means:", scans.mean(axis=1).round(3).tolist())
    for target, part in bundle["targets"].items():
        print(f"{target}: {part['preprocessing']}, {part['components']} components, "
              f"bias subtracted {part['bias'].get(args.scanner, 0.0):.3f}")
    print("result:", predict_sample(scans, args.scanner, bundle))
    if args.offset:
        print(f"after +{args.offset}:", predict_sample(scans + args.offset, args.scanner, bundle))


if __name__ == "__main__":
    main()
