"""Read tables from disk and write predictions back safely. Input files are treated as untrusted."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mlyd.errors import UserError

CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
FORMULA_START = ("=", "+", "-", "@", "\t", "\r", "\n", "\uff1d", "\uff0b", "\uff0d", "\uff20")


def clean(value: object, limit: int = 80) -> str:
    """Make text from a data file safe to print: no control characters, limited length."""
    text = CONTROL.sub("?", str(value))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def guess_separator(path: Path) -> str:
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline(1_000_000)
    counts = {sep: header.count(sep) for sep in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise UserError(f"No file at {path}.")
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".tsv", ".parquet", ".pq"):
        raise UserError(f"Cannot read '{clean(suffix)}' files. Export the table as .csv or .parquet.")
    try:
        if suffix in (".csv", ".tsv"):
            df = pd.read_csv(path, sep=guess_separator(path), encoding="utf-8-sig", low_memory=False)
        else:
            df = pd.read_parquet(path)
    except UnicodeDecodeError as err:
        raise UserError(f"{path.name} is not UTF-8 text. Re-save it as 'CSV UTF-8'.") from err
    except pd.errors.EmptyDataError as err:
        raise UserError(f"{path.name} is empty.") from err
    except (ValueError, OSError) as err:  # includes pandas ParserError and pyarrow ArrowInvalid
        raise UserError(f"{path.name} could not be parsed: {clean(err, 200)}") from err
    return check_table(df)


def check_table(df: pd.DataFrame) -> pd.DataFrame:
    """Checks that apply to files and to DataFrames passed to the Python API."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    repeated = df.columns[df.columns.duplicated()].unique()
    if len(repeated):
        raise UserError(f"Column names must be unique. Repeated: {', '.join(map(clean, repeated))}.")
    reserved = [c for c in df.columns if c.startswith("__mlyd")]
    if reserved:
        raise UserError(f"Column names starting with '__mlyd' are reserved: {', '.join(map(clean, reserved))}.")
    if df.empty:
        raise UserError("The table has no rows.")
    return df.reset_index(drop=True)


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frame_sha256(df: pd.DataFrame) -> str:
    """Fingerprint of the values in a table, used to notice evaluation on the training data."""
    hashes = pd.util.hash_pandas_object(df.astype(str), index=False).to_numpy()
    return hashlib.sha256(np.sort(hashes).tobytes()).hexdigest()


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def escape_formula(value: object) -> object:
    """Stop spreadsheet programs from running a cell as a formula (CSV injection)."""
    if isinstance(value, str) and value.lstrip(" ").startswith(FORMULA_START) and not _is_number(value):
        return "'" + value
    return value


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".parquet", ".pq"):
        df.to_parquet(path, index=False)
        return
    if path.suffix.lower() != ".csv":
        raise UserError("The output file must end in .csv or .parquet.")
    safe = df.copy()
    for column in safe.columns:
        if not pd.api.types.is_numeric_dtype(safe[column]):
            safe[column] = safe[column].astype(object).map(escape_formula)
    safe.columns = [escape_formula(c) for c in safe.columns]
    safe.to_csv(path, index=False)
