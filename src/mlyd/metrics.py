"""Scores and confidence intervals."""

import warnings

import numpy as np
from sklearn import metrics as m

BINARY_CI = ("average_precision", "roc_auc", "brier", "f1")
LOWER_IS_BETTER = ("brier", "log_loss", "mae", "rmse")
BINARY = ("average_precision", "roc_auc", "brier", "log_loss", "f1", "balanced_accuracy")
MULTI = ("f1_macro", "balanced_accuracy", "accuracy", "log_loss")
REGRESSION = ("rmse", "mae", "r2")


def metric_names(task: str, n_classes: int) -> tuple[str, ...]:
    return REGRESSION if task == "regression" else BINARY if n_classes == 2 else MULTI


def classify(p: np.ndarray, threshold: float) -> np.ndarray:
    """Class codes from a probability matrix. The threshold applies to the positive class (code 1)."""
    return (p[:, 1] >= threshold).astype(int) if p.shape[1] == 2 else p.argmax(axis=1)


def one_score(name: str, y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> float:
    """p holds predictions for regression and a probability matrix for classification."""
    if name == "rmse":
        return float(np.sqrt(np.mean((y - p) ** 2)))
    if name == "mae":
        return float(np.mean(np.abs(y - p)))
    if name == "r2":
        return float(m.r2_score(y, p)) if len(y) > 1 else float("nan")
    codes = np.arange(p.shape[1])
    if name == "log_loss":
        return float(m.log_loss(y, p, labels=codes))
    if name in ("average_precision", "roc_auc") and len(np.unique(y)) < 2:
        return float("nan")
    if name == "average_precision":
        return float(m.average_precision_score(y, p[:, 1]))
    if name == "roc_auc":
        return float(m.roc_auc_score(y, p[:, 1]))
    if name == "brier":
        return float(np.mean((p[:, 1] - y) ** 2))
    guess = classify(p, threshold)
    if name == "f1":
        return float(m.f1_score(y, guess, zero_division=0))
    if name == "f1_macro":
        return float(m.f1_score(y, guess, average="macro", zero_division=0))
    if name == "accuracy":
        return float(np.mean(y == guess))
    if name == "balanced_accuracy":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a fold may lack a class
            return float(m.balanced_accuracy_score(y, guess))
    raise ValueError(name)


def all_scores(names, y, p, threshold: float = 0.5) -> dict[str, float]:
    return {name: one_score(name, y, p, threshold) for name in names}


def make_resampler(units: np.ndarray | None, times: np.ndarray | None, seed: int):
    """Return a function that draws row numbers for one bootstrap resample.

    Rows are drawn by unit (group or set of duplicates), or in blocks of consecutive times, because
    treating related rows as independent makes intervals too narrow.
    """
    rng = np.random.default_rng(seed)
    if times is not None:
        codes = np.unique(times, return_inverse=True)[1]
        n = codes.max() + 1
        block = max(1, round(np.sqrt(n)))
        rows = [np.flatnonzero(codes == c) for c in range(n)]

        def draw() -> np.ndarray:
            starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
            return np.concatenate([rows[t] for s in starts for t in range(s, s + block)])

        return draw
    codes = np.unique(units, return_inverse=True)[1]
    n = codes.max() + 1
    if n == len(codes):
        return lambda: rng.integers(0, n, size=n)
    order = np.argsort(codes, kind="stable")
    rows = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    return lambda: np.concatenate([rows[u] for u in rng.integers(0, n, size=n)])


def intervals(names, y, predictions: dict[str, tuple[np.ndarray, float]], draw, repeats: int) -> dict:
    """95% percentile bootstrap intervals for each model, and for the difference to the first one."""
    samples = {model: {name: [] for name in names} for model in predictions}
    for _ in range(repeats):
        i = draw()
        for model, (p, threshold) in predictions.items():
            for name in names:
                samples[model][name].append(one_score(name, y[i], p[i], threshold))

    def interval(values) -> list[float] | None:
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < repeats / 2:
            return None
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]

    first = next(iter(predictions))
    return {
        "ci": {k: {n: interval(v) for n, v in s.items()} for k, s in samples.items()},
        "difference": {
            k: {n: interval(np.subtract(samples[first][n], v)) for n, v in s.items()}
            for k, s in samples.items()
            if k != first
        },
    }
