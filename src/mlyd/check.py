"""A report on a table before any training: types, gaps, duplicates, IDs, imbalance and leakage."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from mlyd.config import Config
from mlyd.errors import UserError
from mlyd.features import preprocessor
from mlyd.io import clean
from mlyd.schema import Column, infer_schema, prepare, to_dicts
from mlyd.split import UNIT
from mlyd.supervised import excluded_columns
from mlyd.target import MIN_ROWS, encode_classes, encode_numbers, guess_task, read_labels

LEAK_SAMPLE = 5_000
LEAK_SCORE = 0.98


def check(df: pd.DataFrame, cfg: Config) -> dict:
    warnings: list[str] = []
    labels = read_labels(df, cfg) if cfg.target else None
    schema = infer_schema(df, cfg, excluded_columns(df, cfg))
    X = prepare(df, schema)
    report: dict = {
        "rows": len(df),
        "schema": to_dicts(schema),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_inputs": int(X.duplicated().sum()),
        "warnings": warnings,
    }
    if len(df) < MIN_ROWS:
        warnings.append(f"Only {len(df)} rows. Training needs at least {MIN_ROWS}, and hundreds for a stable result.")
    if report["duplicate_inputs"]:
        warnings.append(
            f"{report['duplicate_inputs']} rows repeat the inputs of an earlier row. Training keeps copies on the "
            "same side of each split. Find out whether they are real repeats or an export mistake."
        )
    for c in schema:
        if c.kind == "dropped" and c.why.startswith("looks like"):
            warnings.append(f"{clean(c.name)} {c.why}. It will not be used unless you list it under keep.")
        elif c.kind == "many_categories":
            warnings.append(f"{clean(c.name)} has {c.unique} categories. It will be target-encoded inside each fold.")
        if c.kind != "dropped" and c.missing > 0.5:
            warnings.append(f"{clean(c.name)} is {c.missing:.0%} empty.")
    if labels is not None:
        report["target"] = check_target(X, labels, schema, cfg, warnings)
    return report


def check_target(X: pd.DataFrame, labels: pd.Series, schema: list[Column], cfg: Config, warnings: list[str]) -> dict:
    known = labels.notna().to_numpy()
    X, labels = X[known].reset_index(drop=True), labels[known].reset_index(drop=True)
    task = cfg.task if cfg.task in ("classification", "regression") else guess_task(labels)
    out: dict = {"name": cfg.target, "task": task, "missing": int((~known).sum())}
    if out["missing"]:
        warnings.append(
            f"{out['missing']} rows have no target. Use --task semi to learn from them, or --missing-target drop."
        )
    try:
        if task == "classification":
            y, classes = encode_classes(labels, cfg)
            counts = np.bincount(y)
            out["classes"] = {str(c): int(n) for c, n in zip(classes, counts, strict=True)}
            share = counts.min() / counts.sum()
            if share < 0.2:
                warnings.append(
                    f"Imbalanced target: the rarest class is {share:.1%} of rows. Accuracy would mislead; "
                    "average precision is used for two classes and macro F1 for more."
                )
        else:
            y = encode_numbers(labels, cfg)
            out |= {"min": float(y.min()), "median": float(np.median(y)), "max": float(y.max())}
    except UserError as err:
        warnings.append(str(err))
        return out
    conflicts = pd.Series(y).groupby(pd.util.hash_pandas_object(X, index=False).to_numpy()).nunique()
    out["conflicting_inputs"] = int((conflicts > 1).sum())
    if out["conflicting_inputs"] and task == "classification":
        warnings.append(
            f"{out['conflicting_inputs']} sets of identical inputs have different targets. No model can separate them."
        )
    if len(y) >= MIN_ROWS:
        out["leak_suspects"] = leak_suspects(X, y, schema, task, cfg.seed)
        for item in out["leak_suspects"]:
            warnings.append(
                f"Possible leakage: {item['columns']} alone predicts the target almost perfectly "
                f"({item['measure']} {item['score']:.3f}). Would you know it at prediction time? If not, drop it."
            )
        if task == "regression":
            exact = exact_formula(X, y, schema)
            if exact:
                warnings.append(
                    "Possible leakage: the target can be computed exactly from a combination of number columns: "
                    f"{', '.join(exact)}. Drop them if they are parts of the target."
                )
            out["exact_formula"] = exact
    return out


def leak_suspects(X: pd.DataFrame, y: np.ndarray, schema: list[Column], task: str, seed: int) -> list[dict]:
    """Columns that nearly determine the target by themselves, judged by a small cross-validated tree."""
    rows = np.random.default_rng(seed).permutation(len(X))[:LEAK_SAMPLE]
    X, y = X.iloc[rows].reset_index(drop=True), y[rows]
    X[UNIT] = np.arange(len(X))
    classify = task == "classification"
    if classify and np.bincount(y).min() < 3:
        return []
    folds = (StratifiedKFold if classify else KFold)(3, shuffle=True, random_state=seed)
    limits = {"max_leaf_nodes": 32, "min_samples_leaf": 5, "random_state": seed}
    found = []
    for c in schema:
        if c.kind in ("dropped", "text"):
            continue
        tree = DecisionTreeClassifier(**limits) if classify else DecisionTreeRegressor(**limits)
        pipe = Pipeline([("prepare", preprocessor([c], seed, task)), ("tree", tree)])
        if classify:
            p = cross_val_predict(pipe, X, y, cv=folds, method="predict_proba")
            score = roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class="ovr")
        else:
            score = r2_score(y, cross_val_predict(pipe, X, y, cv=folds))
        if score >= LEAK_SCORE:
            found.append({"columns": clean(c.name), "measure": "ROC AUC" if classify else "R2", "score": float(score)})
    return found


def exact_formula(X: pd.DataFrame, y: np.ndarray, schema: list[Column]) -> list[str]:
    """Number columns whose weighted sum reproduces the target, such as casual + registered = total."""
    names = [c.name for c in schema if c.kind == "number" and c.missing == 0 and X[c.name].std() > 0]
    if not names or len(X) < 5 * len(names):
        return []
    Z = X[names].to_numpy()
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    model = LinearRegression().fit(Z, y)
    if r2_score(y, model.predict(Z)) < 1 - 1e-9:
        return []
    weight = np.abs(model.coef_) / np.std(y)
    return [clean(n) for n, w in zip(names, weight, strict=True) if w > 1e-3]
