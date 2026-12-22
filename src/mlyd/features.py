"""The preprocessing pipeline and the unsupervised steps that hybrid models add to it."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from mlyd.schema import MAX_ONEHOT, Column
from mlyd.split import UNIT, Folds


def has_text(schema: list[Column]) -> bool:
    return any(c.kind == "text" for c in schema)


class UnitTargetEncoder(TransformerMixin, BaseEstimator):
    """scikit-learn's TargetEncoder, cross-fitted by unit.

    While fitting, each training row is encoded from the labels of other folds, so it never sees its
    own label, nor the label of a duplicate or of a row in the same group. The last column of X holds
    the unit codes; it steers the folds and is not passed on.
    """

    def __init__(self, seed: int = 0, stratify: bool = True):
        self.seed = seed
        self.stratify = stratify

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y, **_):
        y = np.asarray(y)
        n = 5 if not self.stratify else int(np.clip(np.unique(y, return_counts=True)[1].min(), 2, 5))
        folds = list(Folds("random", n, self.seed, self.stratify).split(X, y))
        encoder = TargetEncoder(cv=folds)
        out = encoder.fit_transform(X.iloc[:, :-1], y)
        self.encoder_ = encoder.set_params(cv=5)  # the fold list is no longer needed
        return out

    def transform(self, X):
        return self.encoder_.transform(X.iloc[:, :-1])


def preprocessor(schema: list[Column], seed: int, encode_for: str | None = None, dense: bool = False) -> Pipeline:
    """Impute, scale and encode.

    encode_for ("classification" or "regression") turns on target encoding for columns with many
    categories. Without it they are one-hot encoded, with the rarest values pooled.
    """
    numeric = [name for c in schema if c.kind in ("number", "date") for name in c.outputs]
    few = [c.name for c in schema if c.kind == "category"]
    many = [c.name for c in schema if c.kind == "many_categories"]
    if encode_for is None:
        few, many = few + many, []
    parts: list[tuple] = []
    if numeric:
        impute = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        parts.append(("numbers", Pipeline([("impute", impute), ("scale", StandardScaler())]), numeric))
    if few:
        onehot = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            max_categories=MAX_ONEHOT + 2,
            sparse_output=has_text(schema),
        )
        parts.append(("categories", onehot, few))
    if many:
        encoder = UnitTargetEncoder(seed, encode_for == "classification")
        encode = Pipeline([("encode", encoder), ("scale", StandardScaler())])
        parts.append(("many_categories", encode, [*many, UNIT]))
    for i, c in enumerate(c for c in schema if c.kind == "text"):
        words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=20_000)
        parts.append((f"text_{i}", words, c.name))
    steps: list[tuple] = [("columns", ColumnTransformer(parts, sparse_threshold=1.0))]
    if dense and has_text(schema):
        steps += [("reduce", TruncatedSVD(50, random_state=seed)), ("rescale", StandardScaler())]
    return Pipeline(steps)


class AnomalyScore(TransformerMixin, BaseEstimator):
    """One output column: how unusual the row looks to an isolation forest (higher is stranger)."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, y=None):
        self.forest_ = IsolationForest(random_state=self.seed).fit(X)
        self.n_features_in_ = self.forest_.n_features_in_
        return self

    def transform(self, X):
        return -self.forest_.score_samples(X).reshape(-1, 1)


class LargestZ(BaseEstimator):
    """Anomaly baseline: the largest absolute standardised value in the row."""

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_ = np.where(self.scale_ > 0, self.scale_, 1.0)
        return self

    def score_samples(self, X):
        return -np.abs((np.asarray(X) - self.mean_) / self.scale_).max(axis=1)


def hybrid_features(steps: list[str], seed: int) -> Pipeline:
    """Keep the original features and append unsupervised ones learned from the training rows."""
    union: list[tuple] = [("original", "passthrough")]
    if "cluster" in steps:
        union.append(("cluster_distance", KMeans(n_clusters=8, n_init=3, random_state=seed)))
    if "anomaly" in steps:
        union.append(("anomaly_score", AnomalyScore(seed)))
    return Pipeline([("add", FeatureUnion(union)), ("rescale", StandardScaler())])
