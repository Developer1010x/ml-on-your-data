"""Clustering, dimensionality reduction and anomaly detection.

None of these has a right answer to score against, so each result comes with an internal metric,
a stability check and, for clusters, the same procedure run on shuffled data.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline

from mlyd import metrics
from mlyd.config import Config, suggest
from mlyd.errors import UserError
from mlyd.features import LargestZ, preprocessor
from mlyd.io import clean
from mlyd.schema import Column, infer_schema, prepare, require_columns, to_dicts
from mlyd.split import TIME, UNIT, add_split_columns, holdout
from mlyd.supervised import excluded_columns
from mlyd.target import MIN_ROWS, encode_classes

SILHOUETTE_SAMPLE = 3_000
STABLE = 0.75
PAIRS = 10
SHUFFLES = 5
CLUSTER_MODELS = ("kmeans", "gaussian_mixture", "hdbscan")
DETECTORS = ("isolation_forest", "local_outlier_factor", "largest_z")


def load(df: pd.DataFrame, cfg: Config, exclude: list[str]) -> tuple[pd.DataFrame, list[Column], Pipeline]:
    if cfg.target:
        raise UserError("This task does not use a target. Remove target, or add the column to drop to ignore it.")
    for name, off in (("calibrate", None), ("hybrid", []), ("refit_all", False), ("label_budget", [])):
        if getattr(cfg, name) != off:
            raise UserError(f"{name} does not apply to this task.")
    if len(df) < MIN_ROWS:
        raise UserError(f"Only {len(df)} rows. At least {MIN_ROWS} are needed.")
    schema = infer_schema(df, cfg, excluded_columns(df, cfg) + exclude)
    return prepare(df, schema), schema, preprocessor(schema, cfg.seed, dense=True)


def to_array(Z) -> np.ndarray:
    return np.asarray(Z.toarray() if hasattr(Z, "toarray") else Z, dtype=float)


def check_models(cfg: Config, known: tuple[str, ...]) -> list[str]:
    for name in cfg.models:
        if name not in known:
            raise UserError(f"Unknown model {name!r}.{suggest(name, list(known))} Choose from: {', '.join(known)}.")
    return cfg.models or list(known)


# --- clustering ---------------------------------------------------------------------------------


def cluster_candidates(cfg: Config, n_rows: int) -> dict[str, object]:
    wanted = check_models(cfg, CLUSTER_MODELS)
    out: dict[str, object] = {}
    for k in range(2, cfg.max_clusters + 1):
        if "kmeans" in wanted:
            out[f"kmeans k={k}"] = KMeans(k, n_init=5, random_state=cfg.seed)
        if "gaussian_mixture" in wanted:
            # Diagonal covariance keeps the number of parameters modest on small tables.
            out[f"gaussian_mixture k={k}"] = GaussianMixture(
                k, covariance_type="diag", n_init=2, reg_covar=1e-3, random_state=cfg.seed
            )
    if "hdbscan" in wanted:
        out["hdbscan"] = HDBSCAN(min_cluster_size=max(5, n_rows // 50), copy=True)
    return out


def internal_scores(Z: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    """Silhouette ignores HDBSCAN noise rows, so always read it next to the noise share."""
    kept = labels >= 0
    k = len(np.unique(labels[kept]))
    out = {"clusters": k, "noise": float(np.mean(~kept)), "silhouette": None, "davies_bouldin": None}
    out["smallest"] = int(np.bincount(labels[kept]).min()) if k else 0
    if 2 <= k < kept.sum():
        n = min(SILHOUETTE_SAMPLE, int(kept.sum()))
        out["silhouette"] = safe_silhouette(Z[kept], labels[kept], n, seed)
        out["davies_bouldin"] = float(davies_bouldin_score(Z[kept], labels[kept]))
    return out


def safe_silhouette(Z: np.ndarray, labels: np.ndarray, n: int, seed: int) -> float | None:
    rows = np.random.default_rng(seed).permutation(len(Z))[:n]
    if len(np.unique(labels[rows])) < 2:
        return None  # the sample missed all but one cluster
    return float(silhouette_score(Z[rows], labels[rows]))


def fresh(model, seed: int):
    model = clone(model)
    return model.set_params(random_state=seed) if "random_state" in model.get_params() else model


def stability(model, Z: np.ndarray, seed: int) -> float:
    """Mean adjusted Rand index between fits on two random 80% subsamples, on the rows they share."""
    rng = np.random.default_rng(seed)
    n = len(Z)
    scores = []
    for i in range(PAIRS):
        a, b = (np.sort(rng.permutation(n)[: int(0.8 * n)]) for _ in range(2))
        la = fresh(model, seed + 2 * i).fit_predict(Z[a])
        lb = fresh(model, seed + 2 * i + 1).fit_predict(Z[b])
        shared = np.intersect1d(a, b)
        scores.append(adjusted_rand_score(la[np.searchsorted(a, shared)], lb[np.searchsorted(b, shared)]))
    return float(np.mean(scores))


def shuffled_silhouettes(model, X: pd.DataFrame, prep: Pipeline, seed: int) -> list[float]:
    """The same model on data whose columns were shuffled separately, which destroys any joint groups."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(SHUFFLES):
        S = pd.DataFrame({c: X[c].to_numpy()[rng.permutation(len(X))] for c in X})
        Z = to_array(clone(prep).fit_transform(S))
        score = internal_scores(Z, fresh(model, seed + i).fit_predict(Z), seed)["silhouette"]
        out.append(-1.0 if score is None else score)
    return out


def cluster_table(df: pd.DataFrame, cfg: Config) -> tuple[list[dict], dict, tuple]:
    X, schema, prep = load(df, cfg, [])
    Z = to_array(prep.fit_transform(X))
    if len(np.unique(Z.round(12), axis=0)) <= cfg.max_clusters:
        raise UserError("There are fewer distinct rows than clusters to try. Lower max_clusters or add columns.")
    models = cluster_candidates(cfg, len(Z))
    rows = []
    for name, model in models.items():
        scores = internal_scores(Z, fresh(model, cfg.seed).fit_predict(Z), cfg.seed)
        rows.append({"model": name} | scores | {"stability": stability(model, Z, cfg.seed)})
    return rows, models, (X, Z, schema, prep)


def pick_clusters(rows: list[dict]) -> str:
    """Highest silhouette among stable candidates; if none is stable, the most stable one."""
    usable = [r for r in rows if r["model"] != "hdbscan" and r["silhouette"] is not None]
    if not usable:
        raise UserError("Only k-means and Gaussian mixtures can be saved, and none of them produced clusters.")
    stable = [r for r in usable if r["stability"] >= STABLE]
    if stable:
        return max(stable, key=lambda r: r["silhouette"])["model"]
    return max(usable, key=lambda r: r["stability"])["model"]


def compare_clusters(df: pd.DataFrame, cfg: Config) -> dict:
    rows, _, (_, _, schema, _) = cluster_table(df, cfg)
    return {
        "task": "cluster",
        "rows": {"all": len(df)},
        "schema": to_dicts(schema),
        "candidates": rows,
        "notes": ["No candidate is the true one. The table shows how separate and how repeatable each grouping is."],
    }


def train_clusters(df: pd.DataFrame, cfg: Config) -> tuple[object, dict]:
    rows, models, (X, Z, schema, prep) = cluster_table(df, cfg)
    chosen = pick_clusters(rows)
    row = next(r for r in rows if r["model"] == chosen)
    pipe = Pipeline([("prepare", prep), ("model", fresh(models[chosen], cfg.seed))])
    labels = pipe.fit(X).predict(X)
    null = shuffled_silhouettes(models[chosen], X, prep, cfg.seed)
    separated = row["silhouette"] > max(null)
    stable = row["stability"] >= STABLE
    verdict = [
        f"{chosen}: silhouette {row['silhouette']:.2f}, against {np.mean(null):.2f} on average when the "
        f"columns are shuffled; stability {row['stability']:.2f} (1 is identical on resampling)."
    ]
    if separated and stable:
        verdict.append("The grouping is repeatable and more separated than shuffled data.")
        verdict.append("That is evidence of structure, not proof that these are natural or useful segments.")
    if not stable:
        verdict.append("WARNING: the groups change when the data is resampled. Do not name or act on them.")
    if not separated:
        verdict.append("WARNING: shuffled data separates just as well. Treat these as slices, not segments.")
    return pipe, {
        "task": "cluster",
        "rows": {"train": len(df)},
        "schema": to_dicts(schema),
        "chosen": chosen,
        "candidates": rows,
        "shuffled_silhouettes": null,
        "profile": profile(df, schema, labels),
        "verdict": " ".join(verdict),
        "notes": ["HDBSCAN is compared but cannot be saved: scikit-learn's version cannot label new rows."],
    }


def profile(df: pd.DataFrame, schema: list[Column], labels: np.ndarray) -> list[dict]:
    """Size of each cluster with medians and most common values in the original units."""
    out = []
    for k in np.unique(labels):
        part = df[labels == k]
        typical = {}
        for c in schema:
            if c.kind == "number":
                typical[c.name] = float(pd.to_numeric(part[c.name], errors="coerce").median())
            elif c.kind == "category" and part[c.name].notna().any():
                typical[c.name] = clean(part[c.name].mode().iloc[0], 30)
        out.append({"cluster": int(k), "rows": len(part), "typical": typical})
    return out


# --- dimensionality reduction --------------------------------------------------------------------


def reduce_report(df: pd.DataFrame, cfg: Config) -> tuple[Pipeline, dict]:
    if cfg.components >= 1 and cfg.components != int(cfg.components):
        raise UserError("components must be a whole number, or a share of variance below 1.")
    X, schema, prep = load(df, cfg, [])
    n = len(X)
    rows = np.random.default_rng(cfg.seed).permutation(n)
    test, fit_rows = rows[: n // 5], rows[n // 5 :]
    Z_fit = to_array(prep.fit(X.iloc[fit_rows]).transform(X.iloc[fit_rows]))
    Z_test = to_array(prep.transform(X.iloc[test]))
    most = min(Z_fit.shape)
    wanted = cfg.components if cfg.components < 1 else int(cfg.components)
    if wanted > most:
        raise UserError(f"components is {wanted}, but this data supports at most {most}.")
    pca = PCA(wanted, svd_solver="full").fit(Z_fit)
    k = int(pca.n_components_)
    total = ((Z_test - Z_fit.mean(axis=0)) ** 2).sum()
    table = []
    for size in sorted({1, 2, 3, 5, 10, 20, 50, k}):
        if size > most:
            continue
        model = PCA(size, svd_solver="full").fit(Z_fit)
        back = model.inverse_transform(model.transform(Z_test))
        table.append(
            {
                "components": size,
                "variance_kept_train": float(model.explained_variance_ratio_.sum()),
                "variance_kept_heldout": float(1 - ((Z_test - back) ** 2).sum() / total),
            }
        )
    half = len(Z_fit) // 2
    if half <= k:
        steady = None
    else:
        a, b = (PCA(k, svd_solver="full").fit(part).components_ for part in (Z_fit[:half], Z_fit[half:]))
        steady = float((np.linalg.svd(a @ b.T, compute_uv=False) ** 2).mean())
    sample = Z_test[:1000]
    neighbours = min(10, (len(sample) - 1) // 2 - 1)
    trust = float(trustworthiness(sample, pca.transform(sample), n_neighbors=neighbours)) if neighbours > 0 else None
    pipe = Pipeline([("prepare", prep), ("model", pca)])
    kept = next(r for r in table if r["components"] == k)["variance_kept_heldout"]
    return pipe, {
        "task": "reduce",
        "rows": {"train": len(fit_rows), "test": len(test)},
        "schema": to_dicts(schema),
        "chosen": f"pca with {k} components",
        "inputs": int(Z_fit.shape[1]),
        "candidates": table,
        "stability": steady,
        "trustworthiness": trust,
        "verdict": (
            f"{k} components keep {kept:.0%} of the variance of held-out rows, from {Z_fit.shape[1]} prepared "
            "columns. Variance kept says nothing about usefulness for predicting a particular target."
        ),
        "notes": [],
    }


# --- anomaly detection ----------------------------------------------------------------------------


def detector(name: str, cfg: Config) -> object:
    if name == "isolation_forest":
        return IsolationForest(n_estimators=300, n_jobs=cfg.n_jobs, random_state=cfg.seed)
    if name == "local_outlier_factor":
        return LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=cfg.n_jobs)
    return LargestZ()


def anomaly_report(df: pd.DataFrame, cfg: Config) -> tuple[Pipeline, dict]:
    wanted = check_models(cfg, DETECTORS)
    notes = []
    exclude = []
    if cfg.label_column:
        require_columns(df, [cfg.label_column], "label_column")
        if df[cfg.label_column].isna().any():
            raise UserError(f"The label column {clean(cfg.label_column)!r} has empty cells.")
        exclude = [cfg.label_column]
        y, classes = encode_classes(df[cfg.label_column], Config(target=cfg.label_column, positive=cfg.positive))
        if len(classes) != 2:
            raise UserError("label_column must have two classes: normal and anomalous.")
    X, schema, prep = load(df, cfg, exclude)
    X = add_split_columns(X, df, cfg)
    fit_rows, test = holdout(X, np.zeros(len(X)), cfg, False)
    Z_fit = to_array(prep.fit(X.iloc[fit_rows]).transform(X.iloc[fit_rows]))
    Z_test = to_array(prep.transform(X.iloc[test]))
    n_flag = max(1, round(cfg.contamination * len(test)))

    scores = {name: -detector(name, cfg).fit(Z_fit).score_samples(Z_test) for name in wanted}
    order = np.random.default_rng(cfg.seed).permutation(len(Z_fit))
    half = len(order) // 2
    table = []
    for name in wanted:
        a, b = (-detector(name, cfg).fit(Z_fit[part]).score_samples(Z_test) for part in (order[:half], order[half:]))
        top_a, top_b = (set(np.argsort(-s)[:n_flag]) for s in (a, b))
        table.append(
            {
                "detector": name,
                "rank_stability": float(spearmanr(a, b).statistic),
                "flag_overlap": len(top_a & top_b) / n_flag,
                "agrees_with_first": float(spearmanr(scores[wanted[0]], scores[name]).statistic),
            }
        )
    result = {
        "task": "anomaly",
        "rows": {"train": len(fit_rows), "test": len(test)},
        "schema": to_dicts(schema),
        "chosen": wanted[0],
        "candidates": table,
        "notes": notes,
    }
    chosen = wanted[0]
    threshold = float(np.sort(scores[chosen])[-n_flag])
    result["score_threshold"] = threshold
    notes.append(
        f"The detector is fixed in advance ({chosen}); labels never choose it. Set models to use another. "
        f"The cut-off is the score exceeded by the top {n_flag} of {len(test)} held-out rows."
    )
    if cfg.label_column:
        y_test = y[test]
        result["label_column"], result["classes"] = cfg.label_column, classes
        if len(np.unique(y_test)) < 2:
            raise UserError("The held-out rows contain only one of the two labels. Use a larger test_size.")
        preds = {name: (np.column_stack([-s, s]), 0.0) for name, s in scores.items()}
        names = ("roc_auc", "average_precision")
        draw = metrics.make_resampler(
            X[UNIT].to_numpy()[test], X[TIME].to_numpy()[test] if cfg.time else None, cfg.seed
        )
        result["test"] = {"scores": {k: metrics.all_scores(names, y_test, p) for k, (p, _) in preds.items()}}
        result["test"] |= metrics.intervals(names, y_test, preds, draw, cfg.bootstrap)
        flagged = scores[chosen] >= threshold
        result["flagged"] = {
            "rows": int(flagged.sum()),
            "precision": float(y_test[flagged].mean()),
            "recall": float(flagged[y_test == 1].mean()),
            "base_rate": float(y_test.mean()),
        }
        ci = result["test"]["ci"][chosen]["roc_auc"]
        if ci is None or ci[0] <= 0.5 <= ci[1]:
            verdict = f"WARNING: {chosen} is not clearly better than guessing (its ROC AUC interval includes 0.5)."
        elif ci[1] < 0.5:
            verdict = (
                f"WARNING: {chosen} is worse than guessing. The labelled anomalies look more ordinary to it than "
                "the normal rows do (its whole ROC AUC interval is below 0.5). Do not use it to find them."
            )
        else:
            verdict = f"{chosen} ranks labelled anomalies above normal rows more often than chance."
        result["verdict"] = verdict + " Unusual rows are not the same thing as faults or fraud."
    else:
        result["verdict"] = (
            "No labels were given, so nobody knows whether the flagged rows are real problems. "
            "Have a person check a sample before acting on them."
        )
    pipe = Pipeline([("prepare", prep), ("model", detector(chosen, cfg))]).fit(X.iloc[fit_rows])
    return pipe, result
