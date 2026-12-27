"""Label-free checks that mark a reading for review. Limits come from source training data."""
import numpy as np

QUANTILE = 0.95


def repeat_rms(scans) -> float:
    """Largest distance of one repeat from the mean of the repeats."""
    scans = np.asarray(scans, dtype=float)
    return float(np.sqrt(((scans - scans.mean(axis=0)) ** 2).mean(axis=1)).max())


def q_and_t2(model, Z, score_variance) -> tuple[np.ndarray, np.ndarray]:
    """Q: part of the spectrum PLS cannot rebuild. T2: distance inside the model space."""
    Z = np.asarray(Z, dtype=float)
    scores = model.transform(Z)
    q = ((Z - model.inverse_transform(scores)) ** 2).sum(axis=1)
    t2 = (scores ** 2 / score_variance).sum(axis=1)
    return q, t2


def fit_limits(model, Z_train, y_train, repeat_values) -> dict:
    variance = model.transform(Z_train).var(axis=0, ddof=1)
    q, t2 = q_and_t2(model, Z_train, variance)
    return {"score_variance": variance,
            "q": float(np.quantile(q, QUANTILE)),
            "t2": float(np.quantile(t2, QUANTILE)),
            "repeat": float(np.quantile(repeat_values, QUANTILE)),
            "y_min": float(np.min(y_train)), "y_max": float(np.max(y_train))}


def reasons(model, z, prediction, repeat_value, limits) -> list[str]:
    """Names of the rules that fire for one reading."""
    q, t2 = q_and_t2(model, np.atleast_2d(z), limits["score_variance"])
    checks = {"repeat": repeat_value > limits["repeat"],
              "q": q[0] > limits["q"],
              "t2": t2[0] > limits["t2"],
              "range": not limits["y_min"] <= prediction <= limits["y_max"]}
    return [name for name, fired in checks.items() if fired]
