"""Read and check the target column."""

import numpy as np
import pandas as pd

from mlyd.config import Config
from mlyd.errors import UserError
from mlyd.io import clean
from mlyd.schema import label, require_columns

MIN_ROWS = 50
MIN_PER_CLASS = 5
MAX_CLASSES = 50


def guess_task(y: pd.Series) -> str:
    y = y.dropna()
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    whole = bool(np.all(np.mod(y.to_numpy(dtype=float), 1) == 0))
    return "classification" if whole and y.nunique() <= 20 else "regression"


def read_labels(df: pd.DataFrame, cfg: Config) -> pd.Series:
    if not cfg.target:
        raise UserError("Name the column to predict with --target, or choose --task cluster, reduce or anomaly.")
    require_columns(df, [cfg.target], "target")
    if cfg.target in (cfg.group, cfg.time):
        raise UserError("The target cannot also be the group or time column.")
    y = df[cfg.target]
    if y.isna().all():
        raise UserError(f"The target column {clean(cfg.target)!r} is empty.")
    if not pd.api.types.is_numeric_dtype(y):
        y = y.astype(object).where(y.notna(), None)
        y = y.map(lambda v: None if v is None or not str(v).strip() else v)
    return y


def encode_classes(y: pd.Series, cfg: Config) -> tuple[np.ndarray, list]:
    """Class codes and class names. For two classes, code 1 is the positive class."""
    y = y.astype(object).map(label)
    counts = y.value_counts()
    name = clean(cfg.target)
    if len(counts) == 1:
        raise UserError(
            f"The target {name!r} has a single class ({clean(counts.index[0])}). "
            "A classifier needs at least two different outcomes in the data."
        )
    if len(counts) > MAX_CLASSES or len(counts) > len(y) / 5:
        raise UserError(
            f"The target {name!r} has {len(counts)} different values in {len(y)} rows, too many for classes. "
            "Is it an ID or free text? For a quantity, make sure every value is a number."
        )
    if counts.min() < MIN_PER_CLASS:
        rare = ", ".join(f"{clean(k)} ({v} rows)" for k, v in counts.items() if v < MIN_PER_CLASS)
        raise UserError(
            f"Too few rows for some classes of {name!r}: {rare}. Each class needs at least {MIN_PER_CLASS}. "
            "Collect more, merge rare classes, or remove them."
        )
    classes = sorted(counts.index, key=lambda v: (isinstance(v, str), v))
    if len(classes) == 2:
        if cfg.positive is not None:
            match = [c for c in classes if str(c) == str(label(cfg.positive))]
            if not match:
                raise UserError(
                    f"positive is {cfg.positive!r}, but the classes are {clean(classes[0])}, {clean(classes[1])}."
                )
            positive = match[0]
        else:
            positive = classes[1] if counts[classes[1]] <= counts[classes[0]] else classes[0]
        classes = [c for c in classes if c != positive] + [positive]
    elif cfg.positive is not None:
        raise UserError("positive only applies when the target has two classes.")
    codes = {c: i for i, c in enumerate(classes)}
    return y.map(codes).to_numpy(dtype=np.int64), classes


def encode_numbers(y: pd.Series, cfg: Config) -> np.ndarray:
    numbers = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numbers).all():
        raise UserError(f"The target {clean(cfg.target)!r} has values that are not finite numbers.")
    if np.ptp(numbers) == 0:
        raise UserError(f"The target {clean(cfg.target)!r} has the same value in every row.")
    return numbers


def select_labelled(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Supervised learning: rows with a target. Missing ones are an error unless the user says drop."""
    y = read_labels(df, cfg)
    missing = int(y.isna().sum())
    notes = []
    if missing:
        if cfg.missing_target == "error":
            raise UserError(
                f"{missing} of {len(y)} rows have no value in {clean(cfg.target)!r}. Use --task semi to learn "
                "from them as unlabelled rows, or --missing-target drop to ignore them."
            )
        notes.append(f"{missing} rows without a target were ignored.")
        df, y = df[y.notna()].reset_index(drop=True), y[y.notna()].reset_index(drop=True)
    if len(df) < MIN_ROWS:
        raise UserError(f"Only {len(df)} rows with a target. At least {MIN_ROWS} are needed to train and test.")
    return df, y, notes
