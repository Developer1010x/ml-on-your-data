"""The supervised candidates. All of them are scikit-learn estimators with fixed, moderate settings."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from mlyd.config import Config, suggest
from mlyd.errors import UserError
from mlyd.features import has_text, hybrid_features, preprocessor
from mlyd.schema import Column
from mlyd.split import Folds

SVM_MAX_ROWS = 5_000
KNN_MAX_ROWS = 50_000
LINEAR = {"classification": "logistic", "regression": "ridge"}


def base_models(task: str, cfg: Config) -> dict[str, object]:
    seed, jobs = cfg.seed, cfg.n_jobs
    slow = {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 8, "min_samples_leaf": 20}
    fast = {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 31, "min_samples_leaf": 20}
    common = {"early_stopping": False, "random_state": seed}
    if task == "classification":
        return {
            "logistic": LogisticRegression(max_iter=2000),
            "random_forest": RandomForestClassifier(300, min_samples_leaf=2, n_jobs=jobs, random_state=seed),
            "boosting_small": HistGradientBoostingClassifier(**slow, **common),
            "boosting_large": HistGradientBoostingClassifier(**fast, **common),
            "knn": KNeighborsClassifier(15, weights="distance", n_jobs=jobs),
            "svm": SVC(random_state=seed),
        }
    return {
        "ridge": Ridge(),
        "random_forest": RandomForestRegressor(300, min_samples_leaf=2, n_jobs=jobs, random_state=seed),
        "boosting_small": HistGradientBoostingRegressor(**slow, **common),
        "boosting_large": HistGradientBoostingRegressor(**fast, **common),
        "knn": KNeighborsRegressor(15, weights="distance", n_jobs=jobs),
        "svm": TransformedTargetRegressor(SVR(), transformer=StandardScaler()),
    }


def candidates(task: str, schema: list[Column], n_rows: int, cfg: Config, folds: Folds) -> tuple[dict, list[str]]:
    """Pipelines to compare, and notes on what was left out and why."""
    notes: list[str] = []
    models = base_models(task, cfg)
    skip: dict[str, str] = {}
    if n_rows > SVM_MAX_ROWS:
        skip["svm"] = f"training time grows faster than the square of the rows (limit {SVM_MAX_ROWS})"
    elif task == "classification" and folds.kind == "time":
        skip["svm"] = "its probabilities need a calibration step that does not work with time-ordered folds"
    if n_rows > KNN_MAX_ROWS:
        skip["knn"] = f"prediction is too slow above {KNN_MAX_ROWS} training rows"
    if has_text(schema):
        reason = "it needs dense input, and word features are sparse"
        skip |= {"boosting_small": reason, "boosting_large": reason}
    for name in cfg.models:
        if name not in models:
            raise UserError(f"Unknown model {name!r}.{suggest(name, list(models))} Choose from: {', '.join(models)}.")
    wanted = cfg.models or list(models)
    for name in wanted:
        if name in skip:
            notes.append(f"{name} skipped: {skip[name]}.")
    wanted = [name for name in wanted if name not in skip]
    if not wanted:
        raise UserError("None of the chosen models can be used on this data. " + " ".join(notes))

    def pipeline(name: str, extra: list[str] | None = None) -> object:
        steps = [("prepare", preprocessor(schema, cfg.seed, task, dense=bool(extra)))]
        if extra:
            steps.append(("hybrid", hybrid_features(extra, cfg.seed)))
        pipe = Pipeline([*steps, ("model", models[name])])
        if name == "svm" and task == "classification":
            return CalibratedClassifierCV(pipe, method="sigmoid", cv=folds, ensemble=False)
        return pipe

    out = {name: pipeline(name) for name in wanted}
    extras = [step for step in ("cluster", "anomaly") if step in cfg.hybrid]
    if extras:
        for name in (LINEAR[task], "boosting_small"):
            if name in out:
                out[f"{name}+{'+'.join(extras)}"] = pipeline(name, extras)
    if "stack" in cfg.hybrid:
        members = [n for n in (LINEAR[task], "random_forest", "boosting_small", "knn") if n in out][:3]
        if folds.kind == "time":
            notes.append("stack skipped: stacking needs every row predicted out of fold, which time order forbids.")
        elif len(members) < 2:
            notes.append("stack skipped: it needs at least two different models.")
        else:
            stack = StackingClassifier if task == "classification" else StackingRegressor
            final = LogisticRegression(max_iter=2000) if task == "classification" else RidgeCV()
            out["stack"] = stack([(n, out[n]) for n in members], final_estimator=final, cv=folds)
    return out, notes
