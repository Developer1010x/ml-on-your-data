"""Train and compare classifiers and regressors."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import precision_recall_curve

from mlyd import metrics
from mlyd.config import Config
from mlyd.errors import UserError
from mlyd.io import clean
from mlyd.models import candidates
from mlyd.schema import Column, infer_schema, prepare, require_columns, to_dicts, to_numbers
from mlyd.split import TIME, UNIT, Folds, add_split_columns, holdout, split_kind
from mlyd.target import encode_classes, encode_numbers, guess_task, select_labelled

IMBALANCED = 0.2


@dataclass
class Problem:
    """A checked dataset, ready to split and fit."""

    task: str
    X: pd.DataFrame
    y: np.ndarray
    schema: list[Column]
    classes: list
    metric: str
    naive: np.ndarray | None
    notes: list[str] = field(default_factory=list)

    @property
    def metric_names(self) -> tuple[str, ...]:
        return metrics.metric_names(self.task, len(self.classes))


def default_metric(task: str, y: np.ndarray, classes: list) -> str:
    if task == "regression":
        return "rmse"
    if len(classes) > 2:
        return "f1_macro"
    return "average_precision" if min(y.mean(), 1 - y.mean()) < IMBALANCED else "roc_auc"


def excluded_columns(df: pd.DataFrame, cfg: Config) -> list[str]:
    """Columns that must never be model inputs."""
    out = [c for c in (cfg.target, cfg.group) if c]
    if cfg.time and cfg.time in df and pd.api.types.is_numeric_dtype(df[cfg.time]):
        out.append(cfg.time)  # a running clock value would only let models extrapolate from row order
    return out


def make_problem(df: pd.DataFrame, cfg: Config) -> Problem:
    df, labels, notes = select_labelled(df, cfg)
    task = cfg.task if cfg.task != "auto" else guess_task(labels)
    if cfg.task == "auto":
        notes.append(f"Task chosen from the target values: {task}. Set --task to override.")
    if cfg.time:
        require_columns(df, [cfg.time], "time")
    schema = infer_schema(df, cfg, excluded_columns(df, cfg))
    X = prepare(df, schema)
    if cfg.duplicates == "drop":
        kept = ~X.assign(__mlyd_target=labels.astype(str)).duplicated()
        if not kept.all():
            notes.append(f"{int((~kept).sum())} exact duplicate rows were dropped.")
            df, labels, X = (part[kept].reset_index(drop=True) for part in (df, labels, X))
    X = add_split_columns(X, df, cfg)
    repeated = len(X) - X[UNIT].nunique()
    if repeated and not cfg.group and not cfg.time and cfg.duplicates == "together":
        notes.append(f"{repeated} rows repeat another row's inputs. Copies are kept on the same side of every split.")
    if task == "classification":
        y, classes = encode_classes(labels, cfg)
    else:
        for name, value in (("calibrate", cfg.calibrate), ("positive", cfg.positive)):
            if value is not None:
                raise UserError(f"{name} only applies to classification.")
        y, classes = encode_numbers(labels, cfg), []
    if (cfg.calibrate or cfg.threshold == "f1") and len(classes) > 2:
        raise UserError("calibrate and threshold tuning are only implemented for two classes.")
    if cfg.calibrate and cfg.time:
        raise UserError("calibrate is not implemented for time-ordered splits.")
    naive = None
    if cfg.naive_column:
        if task != "regression":
            raise UserError("naive_column only applies to regression.")
        require_columns(df, [cfg.naive_column], "naive_column")
        naive = to_numbers(df[cfg.naive_column]).to_numpy()
    metric = cfg.metric or default_metric(task, y, classes)
    allowed = metrics.metric_names(task, len(classes))
    if metric not in allowed:
        raise UserError(f"metric for this task must be one of: {', '.join(allowed)}. Got {metric!r}.")
    return Problem(task, X, y, schema, classes, metric, naive, notes)


def predict_matrix(model, X: pd.DataFrame, task: str, n_classes: int) -> np.ndarray:
    """Predictions for regression, or probabilities with one column per class (0 for unseen classes)."""
    if task == "regression":
        return model.predict(X)
    p = np.zeros((len(X), n_classes))
    p[:, model.classes_] = model.predict_proba(X)
    return p


def make_folds(X: pd.DataFrame, y: np.ndarray, cfg: Config, task: str, notes: list[str]) -> Folds:
    n = cfg.folds
    if task == "classification" and split_kind(cfg) != "time":
        # Count distinct units, because copies of a row cannot be spread over several folds.
        smallest = int(pd.DataFrame({"y": y, "u": X[UNIT].to_numpy()}).groupby("y")["u"].nunique().min())
        if smallest < 2:
            raise UserError(
                "One class appears in a single group or a single distinct row. It cannot be cross-validated."
            )
        if smallest < n:
            notes.append(f"Using {smallest} folds instead of {n}: the rarest class has only {smallest} units.")
            n = smallest
    return Folds(split_kind(cfg), n, cfg.seed, task == "classification", cfg.gap)


def check_training_part(y_train: np.ndarray, n_classes: int) -> None:
    if n_classes and len(np.unique(y_train)) < n_classes:
        raise UserError(
            "After the split, the training part does not contain every class. This happens when a class "
            "occurs in only one group or only at the end of the time range."
        )


def cross_validate(model, X: pd.DataFrame, y: np.ndarray, problem: Problem, folds: Folds) -> dict:
    """Fold scores and out-of-fold predictions. Rows that were never predicted stay NaN."""
    k = len(problem.classes)
    oof = np.full((len(y), k) if k else len(y), np.nan)
    scores = []
    for train, test in folds.split(X, y):
        if k and len(np.unique(y[train])) < 2:
            continue  # early time folds can hold a single class
        fitted = clone(model).fit(X.iloc[train], y[train])
        oof[test] = predict_matrix(fitted, X.iloc[test], problem.task, k)
        scores.append(metrics.all_scores(problem.metric_names, y[test], oof[test]))
    if not scores:
        raise UserError("No fold had two classes in its training part. Use fewer folds or more data.")
    table = pd.DataFrame(scores)
    return {
        "mean": table.mean().to_dict(),
        "sd": table.std(ddof=1).to_dict() if len(table) > 1 else dict.fromkeys(table, 0.0),
        "folds": table[problem.metric].tolist(),
        "oof": oof,
    }


def dummy(task: str) -> object:
    return DummyClassifier(strategy="prior") if task == "classification" else DummyRegressor()


def rank(results: dict[str, dict], metric: str) -> list[str]:
    sign = 1 if metric in metrics.LOWER_IS_BETTER else -1
    return sorted(results, key=lambda name: sign * results[name]["mean"][metric])


def compare_candidates(problem: Problem, X: pd.DataFrame, y: np.ndarray, cfg: Config) -> tuple[dict, dict, Folds]:
    """Cross-validate the baseline and every candidate on the training rows only."""
    folds = make_folds(X, y, cfg, problem.task, problem.notes)
    models, notes = candidates(problem.task, problem.schema, len(X), cfg, folds)
    problem.notes += notes
    results = {"baseline": cross_validate(dummy(problem.task), X, y, problem, folds)}
    for name, model in models.items():
        results[name] = cross_validate(model, X, y, problem, folds)
    return models, results, folds


def hybrid_effect(results: dict[str, dict], problem: Problem) -> list[dict]:
    """Fold-by-fold change from adding a hybrid step. Positive means the hybrid is better."""
    sign = -1 if problem.metric in metrics.LOWER_IS_BETTER else 1
    plain = {k: v for k, v in results.items() if "+" not in k and k not in ("stack", "baseline")}
    out = []
    for name, result in results.items():
        if "+" in name:
            reference = name.split("+")[0]
        elif name == "stack":
            reference = rank(plain, problem.metric)[0]
        else:
            continue
        change = sign * np.subtract(result["folds"], results[reference]["folds"])
        out.append(
            {
                "hybrid": name,
                "compared_with": reference,
                "improvement": float(change.mean()),
                "folds_improved": int((change > 0).sum()),
                "folds": len(change),
            }
        )
    return out


def tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The probability cut-off with the best F1 on out-of-fold predictions."""
    precision, recall, cuts = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1[:-1]))
    return float((cuts[best] + cuts[max(best - 1, 0)]) / 2)  # midway to the next lower score, not on the edge


def without_oof(results: dict[str, dict]) -> dict[str, dict]:
    return {name: {k: v for k, v in r.items() if k != "oof"} for name, r in results.items()}


def summary(problem: Problem, cfg: Config) -> dict:
    info = {
        "task": problem.task,
        "target": cfg.target,
        "metric": problem.metric,
        "split": split_kind(cfg),
        "classes": problem.classes,
        "schema": to_dicts(problem.schema),
    }
    if problem.classes:
        info["class_counts"] = np.bincount(problem.y, minlength=len(problem.classes)).tolist()
    return info


def compare(df: pd.DataFrame, cfg: Config) -> dict:
    problem = make_problem(df, cfg)
    train, test = holdout(problem.X, problem.y, cfg, problem.task == "classification")
    X, y = problem.X.iloc[train].reset_index(drop=True), problem.y[train]
    check_training_part(y, len(problem.classes))
    _, results, _ = compare_candidates(problem, X, y, cfg)
    return summary(problem, cfg) | {
        "rows": {"train": len(train), "test_untouched": len(test)},
        "cv": without_oof(results),
        "ranking": rank(results, problem.metric),
        "hybrid_effect": hybrid_effect(results, problem),
        "notes": problem.notes,
    }


def train(df: pd.DataFrame, cfg: Config) -> tuple[object, dict]:
    problem = make_problem(df, cfg)
    train_rows, test_rows = holdout(problem.X, problem.y, cfg, problem.task == "classification")
    X, y = problem.X.iloc[train_rows].reset_index(drop=True), problem.y[train_rows]
    check_training_part(y, len(problem.classes))
    models, results, folds = compare_candidates(problem, X, y, cfg)
    chosen = next(name for name in rank(results, problem.metric) if name != "baseline")
    model, info = models[chosen], {}

    oof = results[chosen]["oof"]
    if cfg.calibrate:
        model = CalibratedClassifierCV(model, method=cfg.calibrate, cv=folds, ensemble=False)
        after = cross_validate(model, X, y, problem, folds)
        info["calibration"] = {
            "method": cfg.calibrate,
            "cv_before": {k: results[chosen]["mean"][k] for k in ("brier", "log_loss")},
            "cv_after": {k: after["mean"][k] for k in ("brier", "log_loss")},
        }
        oof = after["oof"]
    threshold = 0.5
    if len(problem.classes) == 2:
        if cfg.threshold == "f1":
            seen = ~np.isnan(oof[:, 1])
            threshold = tune_threshold(y[seen], oof[seen, 1])
        else:
            threshold = float(cfg.threshold)

    fitted = clone(model).fit(X, y)
    X_test, y_test = problem.X.iloc[test_rows].reset_index(drop=True), problem.y[test_rows]
    k = len(problem.classes)
    predictions = {
        chosen: (predict_matrix(fitted, X_test, problem.task, k), threshold),
        "baseline": (predict_matrix(dummy(problem.task).fit(X, y), X_test, problem.task, k), 0.5),
    }
    if problem.naive is not None:
        naive = problem.naive[test_rows]
        gaps = np.isnan(naive)
        if gaps.any():
            problem.notes.append(
                f"naive_column is empty in {int(gaps.sum())} test rows; the training mean is used there."
            )
        predictions[f"naive: {clean(cfg.naive_column)}"] = (np.where(gaps, y.mean(), naive), 0.5)
    test = score_with_intervals(problem.task, k, problem.metric, X_test, y_test, predictions, cfg)
    verdict = judge(test, chosen, problem.metric) + never_positive(predictions[chosen], problem.classes)

    if cfg.refit_all:
        fitted = clone(model).fit(problem.X, problem.y)
        problem.notes.append(
            "The saved model was refitted on all rows. The test scores describe the version before that."
        )
    result = summary(problem, cfg) | {
        "rows": {"train": len(train_rows), "test": len(test_rows)},
        "chosen": chosen,
        "threshold": threshold if k == 2 else None,
        "cv": without_oof(results),
        "ranking": rank(results, problem.metric),
        "hybrid_effect": hybrid_effect(results, problem),
        "test": test,
        "verdict": verdict,
        "notes": problem.notes,
    }
    return fitted, result | info


def score_with_intervals(task, n_classes, metric, X, y, predictions, cfg: Config) -> dict:
    names = metrics.metric_names(task, n_classes)
    with_ci = names if task == "regression" else metrics.BINARY_CI if n_classes == 2 else ("f1_macro", "accuracy")
    with_ci = tuple(dict.fromkeys([*with_ci, metric]))
    draw = metrics.make_resampler(X[UNIT].to_numpy(), X[TIME].to_numpy() if cfg.time else None, cfg.seed)
    out = {"scores": {k: metrics.all_scores(names, y, p, t) for k, (p, t) in predictions.items()}}
    return out | metrics.intervals(with_ci, y, predictions, draw, cfg.bootstrap)


def never_positive(prediction: tuple[np.ndarray, float], classes: list) -> str:
    """A model can rank well and still say no to everyone at the given cut-off."""
    p, threshold = prediction
    if len(classes) != 2 or metrics.classify(p, threshold).any():
        return ""
    return (
        f" WARNING: at the cut-off {threshold:.2f} it never predicts {clean(classes[1])}. "
        "Use the probabilities as a ranking, or set threshold to f1 or a lower number."
    )


def judge(test: dict, chosen: str, metric: str) -> str:
    """Compare the chosen model with every reference on the held-out rows."""
    lower = metric in metrics.LOWER_IS_BETTER
    lines = []
    for name, diffs in test["difference"].items():
        interval = diffs[metric]
        if interval is None:
            lines.append(f"Too little test data to compare {chosen} with {name}.")
            continue
        low, high = sorted((-interval[0], -interval[1])) if lower else interval
        if low > 0:
            lines.append(f"{chosen} beats {name} on held-out {metric} (the 95% interval excludes zero).")
        elif high < 0:
            lines.append(f"WARNING: {chosen} is worse than {name} on held-out {metric}. Do not use it.")
        else:
            lines.append(
                f"WARNING: {chosen} is not clearly better than {name} on held-out {metric} "
                "(the 95% interval includes zero)."
            )
    return " ".join(lines)
