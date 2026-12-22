"""Every message a beginner is likely to meet."""

import numpy as np
import pandas as pd
import pytest
from conftest import FAST, customers

from mlyd import UserError, check, predict, train
from mlyd.cli import main


@pytest.mark.parametrize(
    ("change", "settings", "message"),
    [
        (lambda d: d, {"target": "chrun"}, "no column 'chrun'. Did you mean: churn"),
        (lambda d: d, {}, "Name the column to predict"),
        (lambda d: d.assign(churn="no"), {"target": "churn"}, "single class"),
        (lambda d: d.head(20), {"target": "churn"}, "Only 20 rows"),
        (lambda d: d.assign(churn=None), {"target": "churn"}, "is empty"),
        (
            lambda d: d.assign(churn=d["churn"].where(d.index > 9)),
            {"target": "churn"},
            "10 of 400 rows have no value",
        ),
        (lambda d: d, {"target": "customer_id"}, "too many for classes"),
        (
            lambda d: d.assign(churn=["rare"] * 2 + ["no"] * 398),
            {"target": "churn"},
            "Too few rows for some classes",
        ),
        (lambda d: d[["customer_id", "churn"]], {"target": "churn"}, "No usable input columns"),
        (lambda d: d, {"target": "churn", "group": "plan", "time": "joined"}, "either group or time"),
        (lambda d: d, {"target": "churn", "time": "plan"}, "must hold numbers or dates"),
        (lambda d: d, {"target": "churn", "group": "plan"}, "too few for"),
        (lambda d: d, {"target": "churn", "models": ["logistik"]}, "Did you mean: logistic"),
        (lambda d: d, {"target": "churn", "test_sise": 0.1}, "Did you mean: test_size"),
        (lambda d: d, {"target": "churn", "folds": 1}, "folds must be a number from 2"),
        (lambda d: d, {"target": "churn", "positive": "maybe"}, "but the classes are"),
        (lambda d: d, {"target": "churn", "metric": "rmse"}, "metric for this task"),
        (lambda d: d, {"target": "churn", "task": "regression"}, "not finite numbers"),
        (lambda d: d, {"target": "churn", "task": "cluster"}, "does not use a target"),
    ],
)
def test_message(table, change, settings, message):
    with pytest.raises(UserError, match=message):
        train(change(table), **settings)


def test_huge_cardinality_is_reported_and_survives(table):
    table["city"] = [f"city{i % 150}" for i in range(len(table))]
    report = check(table, target="churn")
    assert any("city has 150 categories" in w for w in report["warnings"])
    model = train(table, target="churn", drop=["spend"], **FAST)
    out, _ = predict(model, table.head(5).assign(city="somewhere new"))
    assert len(out) == 5


def test_unseen_categories_are_noted(table):
    model = train(table, target="churn", drop=["spend"], **FAST)
    _, notes = predict(model, table.head(10).assign(plan="platinum"))
    assert notes == ["plan: 10 rows hold a category that training never saw. It is treated as unknown."]


def test_new_data_problems(table):
    model = train(table, target="churn", drop=["spend"], **FAST)
    with pytest.raises(UserError, match="missing columns the model needs: age"):
        predict(model, table.drop(columns="age"))
    with pytest.raises(UserError, match="held numbers in training"):
        predict(model, table.assign(age="forty"))


def test_check_finds_planted_problems(table):
    table["churn_code"] = (table["churn"] == "yes").astype(int)
    table["empty"] = np.nan
    table = pd.concat([table, table.head(7)], ignore_index=True)
    report = check(table.drop(columns="spend"), target="churn")
    kinds = {c["name"]: (c["kind"], c["why"]) for c in report["schema"]}
    assert kinds["customer_id"][0] == "dropped" and kinds["empty"] == ("dropped", "every value is missing")
    assert report["duplicate_rows"] == 7
    assert [s["columns"] for s in report["target"]["leak_suspects"]] == ["churn_code"]


def test_check_finds_parts_that_add_up_to_the_target(rng):
    df = pd.DataFrame(rng.integers(0, 100, (200, 3)), columns=["casual", "registered", "other"])
    df["total"] = df["casual"] + df["registered"]
    report = check(df, target="total")
    assert report["target"]["exact_formula"] == ["casual", "registered"]


def test_check_is_quiet_about_leaks_on_ordinary_data(table):
    assert check(table.drop(columns="spend"), target="churn")["target"]["leak_suspects"] == []


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("empty.csv", b"", "is empty"),
        ("latin.csv", "a,b\ncaf\xe9,1\n".encode("latin-1"), "not UTF-8"),
        ("bad.csv", b'a,b\n1,2,3,4\n"5', "could not be parsed"),
        ("header.csv", b"a,b\n", "no rows"),
        ("sheet.xlsx", b"PK", "Export the table as .csv"),
        ("fake.parquet", b"not parquet", "could not be parsed"),
    ],
)
def test_bad_files_exit_with_a_message(tmp_path, capsys, name, content, message):
    path = tmp_path / name
    path.write_bytes(content)
    assert main(["check", "--data", str(path)]) == 2
    err = capsys.readouterr().err
    assert message in err and "Traceback" not in err


def test_customers_fixture_is_deterministic():
    pd.testing.assert_frame_equal(customers(), customers())
