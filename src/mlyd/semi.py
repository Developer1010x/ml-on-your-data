"""Semi-supervised classification: a few labelled rows plus many unlabelled ones.

Every method is compared with the same kind of model trained on the labelled rows alone. If the
unlabelled rows do not help, the supervised-only model is the one that gets saved.
"""

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier

from mlyd import metrics
from mlyd.config import Config, suggest
from mlyd.errors import UserError
from mlyd.features import preprocessor
from mlyd.schema import Column, infer_schema, prepare
from mlyd.split import UNIT, add_split_columns, holdout
from mlyd.supervised import (
    Problem,
    check_training_part,
    default_metric,
    dummy,
    excluded_columns,
    make_folds,
    never_positive,
    predict_matrix,
    rank,
    score_with_intervals,
    summary,
    tune_threshold,
)
from mlyd.target import encode_classes, guess_task, read_labels

MIN_LABELLED = 20
SUPERVISED = "supervised_only"
UNLABELLED = -1  # scikit-learn's code for "no label"


def methods(schema: list[Column], cfg: Config) -> dict[str, object]:
    def pipe(model, dense: bool = False) -> Pipeline:
        return Pipeline([("prepare", preprocessor(schema, cfg.seed, dense=dense)), ("model", model)])

    logistic = LogisticRegression(max_iter=2000)
    graph = {"kernel": "knn", "n_neighbors": 10, "max_iter": 200}
    out = {
        SUPERVISED: pipe(logistic),
        "self_training": pipe(SelfTrainingClassifier(logistic, threshold=0.9, max_iter=10)),
        "label_propagation": pipe(LabelPropagation(**graph | {"max_iter": 2000}), dense=True),
        "label_spreading": pipe(LabelSpreading(**graph), dense=True),
    }
    for name in cfg.models:
        if name not in out:
            raise UserError(f"Unknown method {name!r}.{suggest(name, list(out))} Choose from: {', '.join(out)}.")
    # The reference is always fitted, whatever the user picks.
    return {k: v for k, v in out.items() if not cfg.models or k in cfg.models or k == SUPERVISED}


def fit(name: str, model, X_labelled, y_labelled, X_unlabelled):
    """Only the semi-supervised methods see the unlabelled rows."""
    model = clone(model)
    if name == SUPERVISED:
        return model.fit(X_labelled, y_labelled)
    X = pd.concat([X_labelled, X_unlabelled], ignore_index=True)
    y = np.concatenate([y_labelled, np.full(len(X_unlabelled), UNLABELLED)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        # Rows with no labelled neighbour divide by zero inside label propagation; see probabilities().
        warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)
        return model.fit(X, y)


def probabilities(model, X, n_classes: int) -> np.ndarray:
    """Rows that the label graph cannot reach have no probability. Give them equal ones."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)
        p = predict_matrix(model, X, "classification", n_classes)
    lost = ~np.isfinite(p).all(axis=1) | (p.sum(axis=1) == 0)
    p[lost] = 1 / n_classes
    return p


def make_semi_problem(df: pd.DataFrame, cfg: Config) -> tuple[Problem, np.ndarray]:
    """Like make_problem, but rows without a label stay in, with code -1."""
    if cfg.time:
        raise UserError("Time-ordered splits are not implemented for semi-supervised learning.")
    for name, off in (("calibrate", None), ("hybrid", []), ("refit_all", False)):
        if getattr(cfg, name) != off:
            raise UserError(f"{name} is not implemented for semi-supervised learning.")
    labels = read_labels(df, cfg)
    known = labels.notna().to_numpy()
    if known.sum() < MIN_LABELLED:
        raise UserError(f"Only {known.sum()} labelled rows. At least {MIN_LABELLED} are needed to train and test.")
    if guess_task(labels) == "regression":
        raise UserError("Semi-supervised regression is not implemented. The target looks like a quantity.")
    codes, classes = encode_classes(labels[known].reset_index(drop=True), cfg)
    y = np.full(len(df), UNLABELLED, dtype=np.int64)
    y[known] = codes
    schema = infer_schema(df, cfg, excluded_columns(df, cfg))
    X = add_split_columns(prepare(df, schema), df, cfg)
    if cfg.threshold == "f1" and len(classes) > 2:
        raise UserError("Threshold tuning is only implemented for two classes.")
    metric = cfg.metric or default_metric("classification", codes, classes)
    if metric not in metrics.metric_names("classification", len(classes)):
        raise UserError(f"metric {metric!r} does not apply to this target.")
    return Problem("classification", X, y, schema, classes, metric, None), known


def split_known(problem: Problem, known: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row numbers: labelled training, held-out test (labelled), unlabelled training."""
    labelled = np.flatnonzero(known)
    X = problem.X.iloc[labelled].reset_index(drop=True)
    train, test = holdout(X, problem.y[labelled], cfg, True)
    train, test = labelled[train], labelled[test]
    units = problem.X[UNIT].to_numpy()
    # An unlabelled copy of a test row, or a row from a test group, must not be used in training.
    unlabelled = np.flatnonzero(~known & ~np.isin(units, units[test]))
    return train, test, unlabelled


def train(df: pd.DataFrame, cfg: Config) -> tuple[object, dict]:
    problem, known = make_semi_problem(df, cfg)
    if known.all():
        raise UserError(
            "Every row has a label, so there is nothing for semi-supervised learning to add. Use ordinary "
            "training, or `mlyd compare --task semi --label-budget 50` to see how few labels would do."
        )
    train_rows, test_rows, extra = split_known(problem, known, cfg)
    X, y = problem.X.iloc[train_rows].reset_index(drop=True), problem.y[train_rows]
    X_extra = problem.X.iloc[extra]
    k = len(problem.classes)
    check_training_part(y, k)
    folds = make_folds(X, y, cfg, "classification", problem.notes)
    models = methods(problem.schema, cfg)
    scores: dict[str, list] = {name: [] for name in models}
    oof = {name: np.zeros((len(y), k)) for name in models}
    units = X[UNIT].to_numpy()
    for fold_train, fold_test in folds.split(X, y):
        usable = X_extra[~X_extra[UNIT].isin(units[fold_test])]
        for name, model in models.items():
            fitted = fit(name, model, X.iloc[fold_train], y[fold_train], usable)
            oof[name][fold_test] = probabilities(fitted, X.iloc[fold_test], k)
            scores[name].append(metrics.all_scores(problem.metric_names, y[fold_test], oof[name][fold_test]))
    cv = {}
    for name, rows in scores.items():
        table = pd.DataFrame(rows)
        cv[name] = {
            "mean": table.mean().to_dict(),
            "sd": table.std(ddof=1).to_dict(),
            "folds": table[problem.metric].tolist(),
        }
    ranking = rank(cv, problem.metric)
    chosen = cfg.models[0] if len(cfg.models) == 1 else choose(cv, ranking, problem.metric)
    fitted = {n: fit(n, m, X, y, X_extra) for n, m in models.items() if n in (chosen, SUPERVISED)}
    X_test, y_test = problem.X.iloc[test_rows].reset_index(drop=True), problem.y[test_rows]
    base = dummy("classification").fit(X, y)
    if cfg.threshold == "f1":
        cuts = {n: tune_threshold(y, oof[n][:, 1]) for n in fitted}
    else:
        cuts = dict.fromkeys(fitted, float(cfg.threshold))
    predictions = {n: (probabilities(m, X_test, k), cuts[n]) for n, m in fitted.items()}
    predictions = {chosen: predictions[chosen]} | predictions
    predictions["baseline"] = (predict_matrix(base, X_test, "classification", k), 0.5)
    test = score_with_intervals("classification", k, problem.metric, X_test, y_test, predictions, cfg)
    info = summary(replace(problem, y=problem.y[known]), cfg)
    return fitted[chosen], info | {
        "task": "semi",
        "rows": {"train_labelled": len(train_rows), "train_unlabelled": len(extra), "test": len(test_rows)},
        "chosen": chosen,
        "threshold": cuts[chosen] if k == 2 else None,
        "cv": cv,
        "ranking": ranking,
        "test": test,
        "verdict": judge_semi(chosen, cv, test, problem.metric) + never_positive(predictions[chosen], problem.classes),
        "notes": problem.notes,
    }


def choose(cv: dict, ranking: list[str], metric: str) -> str:
    """With few labels a higher mean is mostly luck, so a method must win in at least 80% of the folds."""
    sign = -1 if metric in metrics.LOWER_IS_BETTER else 1
    gain = sign * np.subtract(cv[ranking[0]]["folds"], cv[SUPERVISED]["folds"])
    return ranking[0] if describe_gain(gain) == "helps" else SUPERVISED


def judge_semi(chosen: str, cv: dict, test: dict, metric: str) -> str:
    if chosen == SUPERVISED:
        return (
            "The unlabelled rows did not clearly help: no method beat training on the labelled rows alone in at "
            "least 80% of the folds, so the labelled-only model was saved."
        )
    sign = -1 if metric in metrics.LOWER_IS_BETTER else 1
    gain = cv[chosen]["mean"][metric] - cv[SUPERVISED]["mean"][metric]
    text = f"{chosen} scored {gain:+.3f} against labelled rows alone in cross-validation ({metric}). "
    interval = test["difference"][SUPERVISED][metric]
    if interval is None:
        return text + "The test set is too small to confirm it."
    low, high = sorted(sign * v for v in interval)
    if low > 0:
        return text + "The held-out test agrees (its 95% interval excludes zero)."
    if high < 0:
        return text + "WARNING: on the held-out test it is worse. Prefer supervised training."
    return text + "WARNING: the held-out test does not confirm it (its 95% interval includes zero)."


def compare(df: pd.DataFrame, cfg: Config) -> dict:
    """Hide most labels of a labelled dataset, many times, and see whether unlabelled rows help."""
    if not cfg.label_budget:
        raise UserError("Give --label-budget, for example --label-budget 25 50 100, to simulate having few labels.")
    problem, known = make_semi_problem(df, cfg)
    train_rows, test_rows, _ = split_known(problem, known, cfg)
    k = len(problem.classes)
    X_test, y_test = problem.X.iloc[test_rows], problem.y[test_rows]
    sign = -1 if problem.metric in metrics.LOWER_IS_BETTER else 1
    models = methods(problem.schema, cfg)
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for budget in sorted(cfg.label_budget):
        if budget > len(train_rows) / 2:
            raise UserError(f"label_budget {budget} is more than half of the {len(train_rows)} training rows.")
        scores: dict[str, list[float]] = {name: [] for name in models}
        for _ in range(cfg.repeats):
            picked = pick_labels(problem.y[train_rows], budget, k, rng)
            labelled, hidden = train_rows[picked], np.delete(train_rows, picked)
            for name, model in models.items():
                fitted = fit(name, model, problem.X.iloc[labelled], problem.y[labelled], problem.X.iloc[hidden])
                p = probabilities(fitted, X_test, k)
                scores[name].append(metrics.one_score(problem.metric, y_test, p))
        for name, values in scores.items():
            gain = sign * np.subtract(values, scores[SUPERVISED])
            rows.append(
                {
                    "labels": budget,
                    "method": name,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "gain": float(gain.mean()),
                    "times_better": int((gain > 0).sum()),
                    "times_worse": int((gain < 0).sum()),
                    "repeats": cfg.repeats,
                    "effect": "reference" if name == SUPERVISED else describe_gain(gain),
                }
            )
    return summary(replace(problem, y=problem.y[known]), cfg) | {
        "task": "semi",
        "rows": {"train": len(train_rows), "test": len(test_rows)},
        "simulation": rows,
        "notes": [*problem.notes, "Labels were hidden at random. Real labels are rarely missing at random."],
    }


def describe_gain(gain: np.ndarray) -> str:
    """helps or hurts only if at least 80% of the repeats agree with the average."""
    if gain.mean() > 0 and np.mean(gain > 0) >= 0.8:
        return "helps"
    if gain.mean() < 0 and np.mean(gain < 0) >= 0.8:
        return "hurts"
    return "no clear difference"


def pick_labels(y: np.ndarray, budget: int, n_classes: int, rng: np.random.Generator) -> np.ndarray:
    """Random rows to label, with at least two of each class so that every method can be fitted."""
    if budget < 2 * n_classes:
        raise UserError(f"label_budget must be at least {2 * n_classes} for {n_classes} classes.")
    order = rng.permutation(len(y))
    must = np.concatenate([order[y[order] == c][:2] for c in range(n_classes)])
    rest = order[~np.isin(order, must)]
    return np.concatenate([must, rest[: budget - len(must)]])
