"""If anything about the labels leaked into the features or the splits, random labels would look learnable."""

import numpy as np
import pandas as pd
import pytest

from mlyd import compare, train
from mlyd.config import Config
from mlyd.features import preprocessor
from mlyd.schema import infer_schema, prepare
from mlyd.split import TIME, UNIT, Folds, add_split_columns, holdout


def noise(n: int, seed: int) -> pd.DataFrame:
    """Inputs that say nothing about the target, including a column with very many categories."""
    rng = np.random.default_rng(seed)
    data = {f"x{i}": rng.normal(size=n) for i in range(6)}
    data["shop"] = [f"shop{v}" for v in rng.integers(0, n // 3, n)]
    data["target"] = rng.integers(0, 2, n)
    return pd.DataFrame(data)


def test_random_labels_score_at_chance_with_target_encoding_and_every_hybrid():
    aucs: dict[str, list[float]] = {}
    for seed in range(3):
        result = compare(
            noise(600, seed),
            target="target",
            seed=seed,
            folds=3,
            models=["logistic", "boosting_small"],
            hybrid=["cluster", "anomaly", "stack"],
        )
        kinds = {c["name"]: c["kind"] for c in result["schema"]}
        assert kinds["shop"] == "many_categories"
        for name, cv in result["cv"].items():
            aucs.setdefault(name, []).append(cv["mean"]["roc_auc"])
    assert {"logistic+cluster+anomaly", "boosting_small+cluster+anomaly", "stack"} <= set(aucs)
    for name, values in aucs.items():
        # 480 rows per run: one AUC has a standard error near 0.026, the mean of three near 0.015.
        assert abs(np.mean(values) - 0.5) < 0.06, (name, values)


def test_the_random_label_test_can_fail():
    """Encode the category with the labels before splitting, the classic mistake, and noise looks learnable."""
    df = noise(600, 0)
    df["shop"] = df["target"].groupby(df["shop"]).transform("mean")
    result = compare(df, target="target", folds=3, models=["logistic"])
    assert result["cv"]["logistic"]["mean"]["roc_auc"] > 0.7


def test_random_regression_target_has_no_r2():
    df = noise(500, 1).drop(columns="target")
    df["price"] = np.random.default_rng(5).normal(size=len(df))
    result = compare(df, target="price", folds=3, models=["ridge", "boosting_small"], hybrid=["cluster", "stack"])
    assert all(cv["mean"]["r2"] < 0.05 for cv in result["cv"].values())


def test_target_encoding_of_a_training_row_never_uses_its_own_label():
    df = noise(300, 2)
    df["shop"] = [f"only{i}" for i in range(len(df))]
    cfg = Config(target="target", keep=["shop"])
    schema = infer_schema(df[["shop"]], cfg, [])
    X = add_split_columns(prepare(df, schema), df, cfg)
    encoded = preprocessor(schema, 0, "classification").fit_transform(X, df["target"])
    assert abs(np.corrcoef(encoded[:, 0], df["target"])[0, 1]) < 0.2


def with_split_columns(df, **settings):
    cfg = Config(target="target", **settings)
    return add_split_columns(df[["x0"]], df, cfg), cfg


@pytest.mark.parametrize("settings", [{"group": "shop"}, {}])
def test_groups_and_duplicates_stay_together(settings):
    df = noise(300, 3)
    df = pd.concat([df, df.iloc[:100]], ignore_index=True)
    X, cfg = with_split_columns(df, **settings)
    y = df["target"].to_numpy()
    pairs = [holdout(X, y, cfg, True), *Folds("group" if settings else "random", 5, 0, True).split(X, y)]
    for a, b in pairs:
        assert not set(X[UNIT].iloc[a]) & set(X[UNIT].iloc[b])
        assert len(a) + len(b) == len(X)


def test_time_split_trains_only_on_the_past_and_respects_the_gap():
    df = noise(300, 4)
    df["day"] = np.random.default_rng(0).integers(0, 60, len(df))  # shuffled, with ties
    X, cfg = with_split_columns(df, time="day", gap=2)
    for a, b in [holdout(X, None, cfg, False), *Folds("time", 4, 0, False, 2).split(X)]:
        assert X[TIME].iloc[a].max() + 2 < X[TIME].iloc[b].min()


def test_duplicate_rows_with_random_labels_do_not_look_learnable():
    """Copies on both sides of a split would let nearest neighbours recall the label."""
    df = noise(300, 5).drop(columns="shop")
    df = pd.concat([df] * 3, ignore_index=True)
    options = {"target": "target", "folds": 3, "models": ["knn"]}
    together = compare(df, **options)["cv"]["knn"]["mean"]["roc_auc"]
    apart = compare(df, duplicates="keep", **options)["cv"]["knn"]["mean"]["roc_auc"]
    assert together < 0.6 < 0.95 < apart


def test_compare_does_not_depend_on_the_held_out_rows():
    df = noise(300, 6).drop(columns="shop")
    cfg = Config(target="target")
    X = add_split_columns(df.drop(columns="target"), df, cfg)
    _, test = holdout(X, df["target"].to_numpy(), cfg, True)
    options = {"target": "target", "models": ["logistic"], "folds": 3, "duplicates": "keep"}
    before = compare(df, **options)
    changed = df.copy()
    changed.loc[test, "x0"] = 1e6
    after = compare(changed, **options)
    assert before["cv"] == after["cv"]


def test_group_and_split_columns_are_not_inputs():
    df = noise(300, 7)
    model = train(df, target="target", group="shop", models=["logistic"], folds=3, bootstrap=100)
    used = model.estimator.named_steps["prepare"].named_steps["columns"].get_feature_names_out()
    assert not any("shop" in name or "mlyd" in name for name in used)
