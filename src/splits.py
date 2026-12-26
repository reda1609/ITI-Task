"""Grouped folds: all scans of one physical sample stay on the same side."""
import numpy as np


def make_folds(sample_ids, values, n_folds, seed=42) -> list[np.ndarray]:
    """Split unique samples into folds that each cover low to high target values.

    Samples are sorted by target value, cut into blocks of n_folds neighbours,
    and each block is dealt randomly, one sample per fold.
    """
    rng = np.random.default_rng(seed)
    order = np.asarray(sample_ids)[np.argsort(values, kind="stable")]
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for start in range(0, len(order), n_folds):
        block = order[start:start + n_folds]
        for sample, fold in zip(block, rng.permutation(n_folds)):
            folds[fold].append(int(sample))
    return [np.array(sorted(f)) for f in folds]
