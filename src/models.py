"""SNV preprocessing, PLS, and component selection inside the training set."""
import numpy as np
from sklearn.cross_decomposition import PLSRegression

from src.splits import make_folds

MAX_COMPONENTS = 12


def snv(X) -> np.ndarray:
    """Standard Normal Variate: each spectrum gets mean 0 and standard deviation 1."""
    X = np.asarray(X, dtype=float)
    return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, ddof=1, keepdims=True)


def identity(X) -> np.ndarray:
    return np.asarray(X, dtype=float)


def fit_pls(X, y, n_components) -> PLSRegression:
    # scale=False: centre each channel but do not rescale it
    return PLSRegression(n_components=n_components, scale=False).fit(X, y)


def predict(model, X) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float).ravel()


def choose_components(X, y, groups, n_folds=5, seed=0) -> int:
    """Pick the component count by grouped CV, using training data only."""
    samples, first = np.unique(groups, return_index=True)
    folds = make_folds(samples, y[first], n_folds, seed)
    squared = np.zeros(MAX_COMPONENTS)
    for held_out in folds:
        test = np.isin(groups, held_out)
        for k in range(1, MAX_COMPONENTS + 1):
            model = fit_pls(X[~test], y[~test], k)
            squared[k - 1] += ((predict(model, X[test]) - y[test]) ** 2).sum()
    return int(squared.argmin()) + 1
