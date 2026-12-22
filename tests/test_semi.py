import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_moons

from mlyd import UserError, compare, predict, train
from mlyd.semi import choose


def moons(n: int = 600, labelled: int | None = 40) -> pd.DataFrame:
    X, y = make_moons(n, noise=0.08, random_state=0)
    df = pd.DataFrame(X, columns=["a", "b"])
    df["side"] = np.where(y == 1, "up", "down")
    if labelled is not None:
        df["side"] = df["side"].where(np.arange(n) < labelled, None)
    return df


def test_unlabelled_rows_help_when_the_shape_of_the_data_carries_the_answer():
    result = compare(moons(labelled=None), target="side", task="semi", label_budget=[20], repeats=6)
    rows = {r["method"]: r for r in result["simulation"]}
    assert rows["label_spreading"]["effect"] == "helps"
    assert rows["supervised_only"]["effect"] == "reference"


def test_harm_is_reported():
    """The classes cut across the clusters, so following the clusters is wrong."""
    rng = np.random.default_rng(0)
    blob = rng.integers(0, 2, 600)
    df = pd.DataFrame({"a": blob * 8 + rng.normal(size=600), "b": rng.normal(size=600)})
    df["c"] = np.where(df["b"] > 0, "yes", "no")
    result = compare(df, target="c", task="semi", label_budget=[20], repeats=6)
    effects = {r["method"]: r["effect"] for r in result["simulation"]}
    assert "hurts" in effects.values()


def test_train_compares_with_supervised_only_on_the_same_rows():
    df = moons(labelled=60)
    model = train(df, target="side", task="semi", folds=3, bootstrap=100, threshold="f1")
    result = model.result
    assert 0 < result["threshold"] < 1
    assert result["rows"]["train_unlabelled"] == 540
    assert {"supervised_only", "self_training", "label_propagation", "label_spreading"} == set(result["cv"])
    assert "supervised_only" in result["test"]["scores"]
    out, _ = predict(model, moons(50, None))
    assert set(out["prediction"]) <= {"up", "down"}


def test_random_labels_stay_at_chance():
    df = moons(labelled=None)
    df["side"] = np.random.default_rng(0).permutation(df["side"])
    result = compare(df, target="side", task="semi", label_budget=[50], repeats=8)
    for row in result["simulation"]:
        assert abs(row["mean"] - 0.5) < 0.08


def test_unlabelled_copies_of_test_rows_are_left_out():
    df = moons(labelled=60)
    df = pd.concat([df, df.iloc[:60].assign(side=None)], ignore_index=True)
    result = train(df, target="side", task="semi", folds=3, bootstrap=100).result
    assert result["rows"]["train_unlabelled"] == 600 - result["rows"]["test"]


def test_clear_errors():
    with pytest.raises(UserError, match="Every row has a label"):
        train(moons(labelled=None), target="side", task="semi")
    with pytest.raises(UserError, match="Only 10 labelled rows"):
        train(moons(labelled=10), target="side", task="semi")
    with pytest.raises(UserError, match="regression is not implemented"):
        train(moons().assign(side=np.linspace(0, 1, 600)), target="side", task="semi")


def test_a_method_must_win_most_folds_to_be_chosen():
    def scores(*folds):
        return {"folds": list(folds)}

    cv = {"supervised_only": scores(0.8, 0.8, 0.8, 0.8, 0.8), "self_training": scores(0.9, 0.9, 0.8, 0.8, 0.8)}
    assert choose(cv, ["self_training", "supervised_only"], "roc_auc") == "supervised_only"
    cv["self_training"] = scores(0.9, 0.9, 0.9, 0.9, 0.7)
    assert choose(cv, ["self_training", "supervised_only"], "roc_auc") == "self_training"


def test_one_named_method_is_used_and_still_compared():
    options = {"models": ["self_training"], "folds": 3, "bootstrap": 50}
    result = train(moons(labelled=60), target="side", task="semi", **options).result
    assert result["chosen"] == "self_training" and set(result["cv"]) == {"supervised_only", "self_training"}
