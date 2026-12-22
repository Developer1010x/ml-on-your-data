import numpy as np
import pandas as pd
import pytest
from conftest import FAST, customers

from mlyd import evaluate, predict, train
from mlyd.metrics import make_resampler


def test_classification_beats_the_baseline_and_generalises(table):
    model = train(table.drop(columns="spend"), target="churn", **FAST)
    result = model.result
    assert result["task"] == "classification" and result["classes"][1] == "yes"
    assert "beats baseline" in result["verdict"]
    assert result["rows"]["train"] + result["rows"]["test"] == len(table)
    low, high = result["test"]["ci"][result["chosen"]]["roc_auc"]
    assert low < result["test"]["scores"][result["chosen"]]["roc_auc"] < high
    fresh = evaluate(model, customers(300, seed=9))
    assert fresh["test"]["scores"][result["chosen"]]["roc_auc"] > 0.8


def test_regression(table):
    result = train(table.drop(columns="churn"), target="spend", folds=3, bootstrap=100, models=["ridge", "svm"]).result
    assert result["task"] == "regression"
    assert result["test"]["scores"][result["chosen"]]["r2"] > 0.5
    assert "beats baseline" in result["verdict"]


def test_noise_gets_a_warning_not_a_success_message(table):
    table["churn"] = np.random.default_rng(1).permutation(table["churn"])
    result = train(table.drop(columns="spend"), target="churn", **FAST).result
    assert "WARNING" in result["verdict"]


def test_multiclass_with_all_models(table):
    table["plan"] = np.where(table["age"] > 50, "pro", np.where(table["age"] < 33, "basic", "plus"))
    model = train(table, target="plan", folds=3, bootstrap=100)
    assert model.result["metric"] == "f1_macro"
    assert set(model.result["cv"]) >= {
        "logistic",
        "random_forest",
        "boosting_large",
        "knn",
        "svm",
        "baseline",
    }
    out, _ = predict(model, table)
    assert set(out["prediction"]) <= {"basic", "plus", "pro"}
    np.testing.assert_allclose(out.filter(like="probability_").sum(axis=1), 1, atol=1e-6)


def test_calibration_and_threshold(table):
    options = FAST | {"models": ["random_forest"], "calibrate": "sigmoid", "threshold": "f1"}
    result = train(table.drop(columns="spend"), target="churn", **options).result
    assert set(result["calibration"]["cv_after"]) == {"brier", "log_loss"}
    assert 0 < result["threshold"] < 1 and result["threshold"] != 0.5


def test_calibrated_stack_with_groups(table):
    table["household"] = np.arange(len(table)) // 3
    options = {"folds": 3, "bootstrap": 100, "models": ["logistic", "boosting_small"]}
    model = train(
        table.drop(columns="spend"),
        target="churn",
        group="household",
        hybrid=["stack"],
        calibrate="sigmoid",
        **options,
    )
    assert "stack" in model.result["cv"]
    assert model.result["hybrid_effect"][0]["hybrid"] == "stack"


def test_time_split_with_naive_baseline():
    rng = np.random.default_rng(0)
    level = np.cumsum(rng.normal(size=400))
    df = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=400).astype(str), "y": level})
    df["yesterday"] = df["y"].shift(1)
    result = train(
        df, target="y", time="day", naive_column="yesterday", folds=3, bootstrap=100, models=["ridge"]
    ).result
    assert result["split"] == "time"
    assert "naive: yesterday" in result["test"]["scores"]


def test_same_seed_same_result(table):
    options = FAST | {"models": ["boosting_small"]}
    a, b = (train(table, target="churn", drop=["spend"], **options).result for _ in range(2))
    assert a == b


def test_bootstrap_draws_whole_units_and_whole_times():
    units = np.repeat(np.arange(20), 5)
    picked = make_resampler(units, None, 0)()
    assert (np.bincount(units[picked]) % 5 == 0).all()
    blocks = make_resampler(None, units, 0)()
    assert (np.bincount(units[blocks]) % 5 == 0).all()


@pytest.mark.parametrize("n_jobs", [1])
def test_text_column(n_jobs):
    rng = np.random.default_rng(0)
    good, bad = ["great", "lovely", "happy"], ["awful", "broken", "late"]
    filler = ["the", "order", "came", "today", "with", "my", "box", "and", "it", "was"]
    rows = []
    for i in range(200):
        words = [*rng.choice(filler, 6), rng.choice(good if i % 2 else bad)]
        rows.append((" ".join(rng.permutation(words)), "pos" if i % 2 else "neg"))
    df = pd.DataFrame(rows, columns=["review", "mood"])
    options = {"folds": 3, "bootstrap": 100, "n_jobs": n_jobs}
    result = train(df, target="mood", hybrid=["cluster"], models=["logistic", "boosting_small"], **options).result
    assert {c["name"]: c["kind"] for c in result["schema"]}["review"] == "text"
    assert any("boosting_small skipped" in n for n in result["notes"])
    assert result["test"]["scores"][result["chosen"]]["roc_auc"] > 0.95


def test_model_that_never_says_yes_is_pointed_out(table):
    options = FAST | {"models": ["logistic"], "threshold": 1.0}
    assert "never predicts yes" in train(table, target="churn", drop=["spend"], **options).result["verdict"]
