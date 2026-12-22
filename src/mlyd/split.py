"""Splits that keep related rows together, or keep the future out of the past.

The unit codes and time codes travel inside the feature table as two hidden columns, so that every
nested step (stacking, calibration) splits by the same rule. They are never
model inputs: the preprocessing step selects its columns by name.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from mlyd.config import Config
from mlyd.errors import UserError
from mlyd.schema import is_iso_date, parse_dates, require_columns

UNIT = "__mlyd_unit__"  # rows with the same code always stay on the same side of a split
TIME = "__mlyd_time__"  # position of the row's timestamp in time order


class Folds:
    """A cross-validation splitter that reads the hidden columns of X.

    kind "random": units are shuffled (stratified for classification).
    kind "group":  the same, balancing groups of very different sizes.
    kind "time":   every fold trains on the past and scores on what follows.
    """

    def __init__(self, kind: str, n_splits: int, seed: int, stratify: bool, gap: int = 0):
        self.kind, self.n_splits, self.seed, self.stratify, self.gap = kind, n_splits, seed, stratify, gap

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X: pd.DataFrame, y=None, groups=None):
        n, seed = self.n_splits, self.seed
        rows = np.arange(len(X))
        if self.kind == "time":
            times, codes = np.unique(X[TIME].to_numpy(), return_inverse=True)
            if len(times) < n + 1 + self.gap:
                raise UserError(f"Only {len(times)} distinct times: too few for {n} time-ordered folds.")
            for train, test in TimeSeriesSplit(n, gap=self.gap).split(times):
                yield rows[codes <= train[-1]], rows[(codes >= test[0]) & (codes <= test[-1])]
            return
        units = X[UNIT].to_numpy()
        if self.kind == "group":
            if len(np.unique(units)) < n:
                raise UserError(f"Only {len(np.unique(units))} distinct groups: too few for {n} folds.")
            splitter = StratifiedGroupKFold if self.stratify else GroupKFold
            yield from splitter(n, shuffle=True, random_state=seed).split(X, y, units)
            return
        # Split distinct units, then expand to rows.
        _, first, codes = np.unique(units, return_index=True, return_inverse=True)
        if self.stratify:
            parts = StratifiedKFold(n, shuffle=True, random_state=seed).split(first, np.asarray(y)[first])
        else:
            parts = KFold(n, shuffle=True, random_state=seed).split(first)
        for train, test in parts:
            yield rows[np.isin(codes, train)], rows[np.isin(codes, test)]


def split_kind(cfg: Config) -> str:
    return "group" if cfg.group else "time" if cfg.time else "random"


def add_split_columns(X: pd.DataFrame, df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    X = X.copy()
    if cfg.group:
        require_columns(df, [cfg.group], "group")
        if df[cfg.group].isna().any():
            raise UserError(f"The group column {cfg.group!r} has empty cells. Fill or remove those rows.")
        units = pd.factorize(df[cfg.group])[0]
    elif cfg.duplicates == "together":
        units = pd.factorize(pd.util.hash_pandas_object(X, index=False))[0]
    else:
        units = np.arange(len(X))
    times = np.zeros(len(X), dtype=np.int64)
    if cfg.time:
        require_columns(df, [cfg.time], "time")
        s = df[cfg.time]
        if not pd.api.types.is_numeric_dtype(s):
            if not is_iso_date(s):
                raise UserError(f"The time column {cfg.time!r} must hold numbers or dates like 2026-01-31.")
            s = parse_dates(s)
        if s.isna().any():
            raise UserError(f"The time column {cfg.time!r} has {int(s.isna().sum())} empty or unreadable cells.")
        times = np.unique(s.to_numpy(), return_inverse=True)[1]
    X[UNIT], X[TIME] = units.astype(np.int64), times.astype(np.int64)
    return X


def holdout(X: pd.DataFrame, y, cfg: Config, stratify: bool) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers for training and for the held-out test set."""
    kind = split_kind(cfg)
    if kind == "time":
        codes = X[TIME].to_numpy()
        times = np.unique(codes)
        start = int(len(times) * (1 - cfg.test_size))
        if start - cfg.gap < 1:
            raise UserError("Too few distinct times to hold out a test period.")
        rows = np.arange(len(X))
        return rows[codes < times[start - cfg.gap]], rows[codes >= times[start]]
    folds = Folds(kind, max(2, round(1 / cfg.test_size)), cfg.seed, stratify)
    return next(folds.split(X, y))
