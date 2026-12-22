"""Decide what each column is, and turn raw tables into the columns the models see.

`prepare` uses no statistics from the data, only the fixed schema. Everything that learns from
data (medians, scales, category encodings, text vocabularies) lives in the scikit-learn pipeline.
"""

import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from mlyd.config import Config, suggest
from mlyd.errors import UserError
from mlyd.io import clean

MAX_ONEHOT = 30
MISSING = "(missing)"
ID_NAME = re.compile(r"(^|[\W_])(id|uuid|guid|key|index|instant|no)$", re.IGNORECASE)
CAMEL_ID = re.compile(r"[a-z](ID|Id)$")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ].*)?$")
DATE_PARTS = ("year", "month", "day", "weekday", "hour")


@dataclass
class Column:
    name: str
    kind: str  # number, category, many_categories, text, date or dropped
    unique: int
    missing: float
    levels: list[str] = field(default_factory=list)  # known values of a category column
    log: bool = False
    why: str = ""

    @property
    def outputs(self) -> list[str]:
        if self.kind == "date":
            return [f"{self.name}__{part}" for part in DATE_PARTS]
        return [] if self.kind == "dropped" else [self.name]


def require_columns(df: pd.DataFrame, names: list[str], what: str) -> None:
    for name in names:
        if name not in df.columns:
            options = [clean(c) for c in df.columns]
            hint = suggest(str(name), options) or f" Columns are: {', '.join(options[:20])}."
            raise UserError(f"{what}: there is no column {clean(name)!r}.{hint}")


def parse_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.tz_localize(None) if s.dt.tz is not None else s
    dates = pd.to_datetime(s, format="ISO8601", errors="coerce", utc=True)
    return dates.dt.tz_localize(None)


def is_iso_date(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return False
    sample = s.dropna().astype(str).head(200)
    return len(sample) > 0 and all(ISO_DATE.match(v) for v in sample)


def describe_column(s: pd.Series, cfg: Config) -> Column:
    name, n = s.name, len(s)
    values = s.dropna()
    unique = int(values.astype(str).nunique() if values.dtype == object else values.nunique())
    col = Column(name, "number", unique, float(s.isna().mean()), log=name in cfg.log1p)

    def dropped(why: str) -> Column:
        col.kind, col.why = "dropped", why
        return col

    if name in cfg.drop:
        return dropped("you asked for it")
    if unique == 0:
        return dropped("every value is missing")
    if unique == 1 and col.missing == 0:
        return dropped("only one value")
    if name in cfg.text:
        col.kind = "text"
        return col
    numeric = pd.api.types.is_numeric_dtype(s) and name not in cfg.categorical
    if is_iso_date(s) and name not in cfg.categorical:
        col.kind = "date"
        return col
    share_unique = unique / len(values)
    if name not in cfg.keep and len(values) >= 20:
        named_id = bool(ID_NAME.search(name) or CAMEL_ID.search(name)) and share_unique > 0.95
        if numeric:
            whole = pd.api.types.is_integer_dtype(s)
            counter = whole and unique == n and set(np.diff(values.to_numpy())) == {1}
            if counter or (named_id and whole):
                return dropped("looks like a row number or ID")
        elif not looks_like_text(values, share_unique) and (named_id or share_unique > 0.95):
            return dropped("looks like an ID: almost every value is different")
    if numeric:
        return col
    if name not in cfg.categorical and looks_like_text(values, share_unique):
        col.kind = "text"
    elif unique <= MAX_ONEHOT:
        col.kind = "category"
        col.levels = sorted(set(as_category(values)))
    else:
        col.kind = "many_categories"
    return col


def looks_like_text(values: pd.Series, share_unique: float) -> bool:
    words = values.astype(str).head(2000).str.split().str.len().mean()
    return words >= 4 and share_unique > 0.2


def label(value: object) -> object:
    """A plain Python value, with 1.0 and 1 treated as the same category."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def as_category(s: pd.Series) -> pd.Series:
    out = s.astype(object).map(lambda v: MISSING if pd.isna(v) else str(label(v)))
    return out.astype(object)


def infer_schema(df: pd.DataFrame, cfg: Config, exclude: list[str]) -> list[Column]:
    for setting in ("drop", "keep", "categorical", "text", "log1p"):
        require_columns(df, getattr(cfg, setting), setting)
    schema = [describe_column(df[c], cfg) for c in df.columns if c not in exclude]
    wrong = [c.name for c in schema if c.log and c.kind != "number"]
    if wrong:
        raise UserError(f"log1p only works on number columns. Not numbers: {', '.join(map(clean, wrong))}.")
    if not any(c.outputs for c in schema):
        reasons = "; ".join(f"{clean(c.name)}: {c.why}" for c in schema) or "there are no other columns"
        raise UserError(f"No usable input columns are left ({reasons}). Use keep to force one in.")
    return schema


def to_numbers(s: pd.Series) -> pd.Series:
    numbers = pd.to_numeric(s, errors="coerce").astype("float64")
    bad = numbers.isna() & s.notna()
    if bad.any():
        examples = ", ".join(repr(clean(v, 20)) for v in s[bad].unique()[:3])
        raise UserError(
            f"Column {clean(s.name)!r} held numbers in training but has {int(bad.sum())} values that are not "
            f"numbers here, for example {examples}. Fix them or leave those cells empty."
        )
    return numbers.replace([np.inf, -np.inf], np.nan)


def prepare(df: pd.DataFrame, schema: list[Column]) -> pd.DataFrame:
    used = [c for c in schema if c.kind != "dropped"]
    absent = [clean(c.name) for c in used if c.name not in df.columns]
    if absent:
        raise UserError(f"The data is missing columns the model needs: {', '.join(absent)}.")
    out: dict[str, pd.Series] = {}
    for c in used:
        s = df[c.name]
        if c.kind == "number":
            x = to_numbers(s)
            out[c.name] = np.sign(x) * np.log1p(x.abs()) if c.log else x
        elif c.kind == "text":
            out[c.name] = s.astype(object).where(s.notna(), "").astype(str).astype(object)
        elif c.kind == "date":
            d = parse_dates(s)
            parts = (d.dt.year, d.dt.month, d.dt.day, d.dt.day_of_week, d.dt.hour)
            for name, part in zip(c.outputs, parts, strict=True):
                out[name] = part.astype("float64")
        else:
            out[c.name] = as_category(s)
    return pd.DataFrame(out, index=df.index)


def unseen_categories(X: pd.DataFrame, schema: list[Column]) -> dict[str, int]:
    """Rows per category column whose value was not present in training."""
    counts = {c.name: int((~X[c.name].isin(c.levels)).sum()) for c in schema if c.kind == "category"}
    return {name: n for name, n in counts.items() if n}


def to_dicts(schema: list[Column]) -> list[dict]:
    return [asdict(c) for c in schema]
