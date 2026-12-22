"""The Python API. The command line calls exactly these functions."""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from mlyd import bundle, metrics, report, semi, supervised, unsupervised
from mlyd import check as checks
from mlyd.config import Config, make_config
from mlyd.errors import UserError
from mlyd.io import check_table, clean, frame_sha256, read_table
from mlyd.schema import (
    Column,
    is_iso_date,
    label,
    parse_dates,
    prepare,
    require_columns,
    to_numbers,
    unseen_categories,
)
from mlyd.split import UNIT, add_split_columns

Data = str | Path | pd.DataFrame


@dataclass
class Model:
    """A trained pipeline together with everything needed to use and audit it."""

    estimator: object
    meta: dict

    def save(self, folder: str | Path, force: bool = False) -> Path:
        return bundle.save(self.estimator, self.meta, self.report(), folder, force)

    def report(self) -> str:
        return report.markdown(self.meta)

    @property
    def result(self) -> dict:
        return self.meta["result"]

    @property
    def schema(self) -> list[Column]:
        return [Column(**c) for c in self.result["schema"]]


def _open(data: Data | None, config: str | Path | None, settings: dict) -> tuple[pd.DataFrame, Config]:
    cfg, configured = make_config(config, **settings)
    data = data if data is not None else configured
    if data is None:
        raise UserError("No data given. Pass --data, or put 'data:' in the config file.")
    df = check_table(data) if isinstance(data, pd.DataFrame) else read_table(data)
    return df, cfg


def _limited(cfg: Config, work: Callable, *args):
    with threadpool_limits(cfg.n_jobs):
        return work(*args)


def check(data: Data | None = None, config: str | Path | None = None, **settings) -> dict:
    df, cfg = _open(data, config, settings)
    return _limited(cfg, checks.check, df, cfg)


def compare(data: Data | None = None, config: str | Path | None = None, **settings) -> dict:
    """Cross-validate the candidates. Never scores the held-out test rows and never saves a model."""
    df, cfg = _open(data, config, settings)
    if cfg.label_budget and cfg.task != "semi":
        raise UserError("label_budget needs --task semi.")
    work = {
        "semi": semi.compare,
        "cluster": unsupervised.compare_clusters,
        "reduce": lambda *a: unsupervised.reduce_report(*a)[1],
        "anomaly": lambda *a: unsupervised.anomaly_report(*a)[1],
    }.get(cfg.task, supervised.compare)
    return _limited(cfg, work, df, cfg)


def train(data: Data | None = None, config: str | Path | None = None, **settings) -> Model:
    df, cfg = _open(data, config, settings)
    if cfg.label_budget and cfg.task == "semi":
        cfg.label_budget = []  # the budget only drives `compare`
    work = {
        "semi": semi.train,
        "cluster": unsupervised.train_clusters,
        "reduce": unsupervised.reduce_report,
        "anomaly": unsupervised.anomaly_report,
    }.get(cfg.task, supervised.train)
    estimator, result = _limited(cfg, work, df, cfg)
    meta = {
        "seed": cfg.seed,
        "config": dataclasses.asdict(cfg),
        "data": {"rows": len(df), "columns": df.shape[1], "sha256_of_values": frame_sha256(df)},
        "result": result,
    }
    return Model(estimator, meta)


def load(folder: str | Path) -> Model:
    return Model(*bundle.load(folder))


def _inputs(model: Model, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    schema = model.schema
    X = prepare(df, schema)
    notes = [
        f"{clean(name)}: {n} rows hold a category that training never saw. It is treated as unknown."
        for name, n in unseen_categories(X, schema).items()
    ]
    # Calibrated and stacked models check the column list, so the hidden split columns must exist.
    # They only steer splits during training and have no effect here.
    hidden = Config(duplicates="keep")
    return add_split_columns(X, df, hidden), notes


def predict(model: Model | str | Path, data: Data, keep: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Predictions for new rows, and notes about anything odd in them."""
    model = load(model) if not isinstance(model, Model) else model
    df = check_table(data) if isinstance(data, pd.DataFrame) else read_table(data)
    keep = keep or []
    require_columns(df, keep, "keep")
    X, notes = _inputs(model, df)
    result = model.result
    task, est = result["task"], model.estimator
    out: dict[str, object] = {}
    if task == "regression":
        out["prediction"] = est.predict(X)
    elif task in ("classification", "semi"):
        classes = result["classes"]
        p = semi.probabilities(est, X, len(classes))
        codes = metrics.classify(p, result["threshold"] if len(classes) == 2 else 0.5)
        out["prediction"] = [classes[c] for c in codes]
        for i, name in enumerate(classes):
            out[f"probability_{name}"] = p[:, i]
    elif task == "cluster":
        out["cluster"] = est.predict(X)
    elif task == "reduce":
        for i, column in enumerate(est.transform(X).T, start=1):
            out[f"component_{i}"] = column
    else:
        score = -est.score_samples(X)
        out["anomaly_score"] = score
        out["flagged"] = score >= result["score_threshold"]
    columns = {name: df[name] for name in keep if name not in out}
    return pd.DataFrame(columns | out, index=df.index), notes


def evaluate(model: Model | str | Path, data: Data) -> dict:
    """Score a saved model on labelled rows it has not seen."""
    model = load(model) if not isinstance(model, Model) else model
    df = check_table(data) if isinstance(data, pd.DataFrame) else read_table(data)
    result = model.result
    cfg = Config(**model.meta["config"])
    task = result["task"]
    notes = []
    if frame_sha256(df) == model.meta["data"]["sha256_of_values"]:
        notes.append("WARNING: this is the table the model was trained on. These scores are too optimistic.")
    if task in ("cluster", "reduce"):
        raise UserError(f"There is no right answer to score a '{task}' model against. Read its report.md instead.")
    column = result.get("target") or result.get("label_column")
    if not column:
        raise UserError("This anomaly model was trained without label_column, so there is nothing to score against.")
    require_columns(df, [column], "target")
    known = df[column].notna()
    if not known.all():
        notes.append(f"{int((~known).sum())} rows without a label were ignored.")
        df = df[known].reset_index(drop=True)
    if df.empty:
        raise UserError("No row has a label.")
    X, more = _inputs(model, df)
    if cfg.group or cfg.time:
        X = add_split_columns(X.iloc[:, :-2], df, cfg)
    if task == "regression":
        y = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise UserError(f"{clean(column)} has values that are not finite numbers.")
        predictions = {result["chosen"]: (model.estimator.predict(X), 0.5)}
        k = 0
    else:
        classes = result["classes"]
        codes = {str(c): i for i, c in enumerate(classes)}
        y = df[column].map(lambda v: codes.get(str(label(v)), -1)).to_numpy()
        if (y < 0).any():
            strange = df[column][y < 0].iloc[0]
            raise UserError(f"{clean(column)} has a class the model does not know: {clean(strange)!r}.")
        k = len(classes)
        if task == "anomaly":
            s = -model.estimator.score_samples(X)
            predictions = {result["chosen"]: (np.column_stack([-s, s]), result["score_threshold"])}
        else:
            p = semi.probabilities(model.estimator, X, k)
            predictions = {result["chosen"]: (p, result["threshold"] if k == 2 else 0.5)}
    if task == "anomaly":
        names = ("roc_auc", "average_precision")
        draw = metrics.make_resampler(X[UNIT].to_numpy(), None, cfg.seed)
        test = {"scores": {n: metrics.all_scores(names, y, p, t) for n, (p, t) in predictions.items()}}
        test |= metrics.intervals(names, y, predictions, draw, cfg.bootstrap)
    else:
        kind = "regression" if task == "regression" else "classification"
        test = supervised.score_with_intervals(kind, k, result["metric"], X, y, predictions, cfg)
    return {
        "task": task,
        "rows": {"evaluated": len(df)},
        "chosen": result["chosen"],
        "test": test,
        "notes": notes + more,
    }


def lag_features(data: Data, time: str, column: str, lags: list[str], group: str | None = None) -> pd.DataFrame:
    """Add past values of a column, looked up by elapsed time, so gaps in the series stay gaps.

    A lag of 24h is only honest if you will really know the value from 24 hours ago when you predict.
    """
    df = check_table(data) if isinstance(data, pd.DataFrame) else read_table(data)
    require_columns(df, [time, column, *([group] if group else [])], "lags")
    if not is_iso_date(df[time]):
        raise UserError(f"{clean(time)} must hold dates like 2026-01-31 or 2026-01-31 14:00.")
    when = parse_dates(df[time])
    if when.isna().any():
        raise UserError(f"{clean(time)} has empty or unreadable dates.")
    key = df[group].astype(str) if group else pd.Series("", index=df.index)
    index = pd.MultiIndex.from_arrays([key, when])
    if index.duplicated().any():
        raise UserError("Several rows share the same time. Name the column that tells the series apart with --group.")
    values = pd.Series(to_numbers(df[column]).to_numpy(), index=index)
    for lag in lags:
        try:
            step = pd.Timedelta(lag)
        except ValueError as err:
            raise UserError(f"Cannot read the lag {lag!r}. Write it like 24h or 7D.") from err
        if step <= pd.Timedelta(0):
            raise UserError("A lag must be positive. Anything else would copy the present or the future.")
        past = pd.MultiIndex.from_arrays([key, when - step])
        df[f"{column}_lag_{lag}"] = values.reindex(past).to_numpy()
    return df
