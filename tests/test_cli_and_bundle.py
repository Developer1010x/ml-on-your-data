import json
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import skops.io
from conftest import FAST, customers
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from mlyd import UserError, lag_features, load, predict, train
from mlyd.cli import main
from mlyd.io import file_sha256, write_table

FLAGS = ["--folds", "3", "--bootstrap", "100", "--models", "logistic", "--drop", "spend"]


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_full_round_trip(tmp_path, capsys, suffix):
    data, new, out = tmp_path / f"my.{suffix}", tmp_path / f"new.{suffix}", tmp_path / f"out.{suffix}"
    write_table(customers(), data)
    write_table(customers(200, seed=3), new)
    model = tmp_path / "m"
    assert main(["check", "--data", str(data), "--target", "churn"]) == 0
    assert main(["compare", "--data", str(data), "--target", "churn", *FLAGS]) == 0
    assert main(["train", "--data", str(data), "--target", "churn", "--out", str(model), *FLAGS]) == 0
    assert main(["evaluate", "--model", str(model), "--data", str(new)]) == 0
    argv = ["predict", "--model", str(model), "--data", str(new), "--out", str(out), "--keep", "customer_id"]
    assert main(argv) == 0
    capsys.readouterr()
    table = pd.read_csv(out) if suffix == "csv" else pd.read_parquet(out)
    assert list(table) == ["customer_id", "prediction", "probability_no", "probability_yes"]
    meta = json.loads((model / "meta.json").read_text())
    assert meta["seed"] == 0 and "scikit-learn" in meta["versions"] and meta["result"]["test"]["scores"]
    assert main(["train", "--data", str(data), "--target", "churn", "--out", str(model), *FLAGS]) == 2
    assert "already holds a model" in capsys.readouterr().err
    main(["evaluate", "--model", str(model), "--data", str(data)])
    assert "too optimistic" in capsys.readouterr().out


def test_yaml_config_with_flag_override(tmp_path, table):
    write_table(table, tmp_path / "d.csv")
    text = "data: d.csv\ntarget: churn\ndrop: [spend]\nmodels: [logistic]\nfolds: 3\nbootstrap: 100\nseed: 1\n"
    (tmp_path / "c.yaml").write_text(text)
    model = train(config=tmp_path / "c.yaml", seed=7)
    assert model.meta["seed"] == 7 and model.meta["config"]["folds"] == 3


def assert_survives_saving(model, data, folder):
    before, _ = predict(model, data)
    after, _ = predict(model.save(folder), data)
    pd.testing.assert_frame_equal(before, after)


def test_every_kind_of_model_can_be_saved_and_loaded(tmp_path, monkeypatch):
    """Each estimator needs its internal types on the allow-list, so save one of each."""
    table = customers(150)
    table["shop"] = [f"s{i % 50}" for i in range(len(table))]
    unlabelled = table.assign(churn=table["churn"].where(table.index < 100, None))
    chosen = []
    pick = lambda results, metric: sorted(results, key=lambda name: name != chosen[-1])  # noqa: E731
    monkeypatch.setattr("mlyd.supervised.rank", pick)
    small = {"folds": 2, "bootstrap": 50}
    for target, other, linear in (("churn", "spend", "logistic"), ("spend", "churn", "ridge")):
        for name in (f"{linear}+cluster+anomaly", "random_forest", "boosting_small", "knn", "svm", "stack"):
            chosen.append(name)
            models = [linear, "random_forest"] if name == "stack" else [name.split("+")[0]]
            hybrid = ["stack"] if name == "stack" else ["cluster", "anomaly"] if "+" in name else []
            model = train(table, target=target, drop=[other], models=models, hybrid=hybrid, **small)
            assert model.result["chosen"] == name
            assert_survives_saving(model, table, tmp_path / f"{target}-{name}")
    for method in ("sigmoid", "isotonic"):
        chosen.append("logistic")
        model = train(table, target="churn", drop=["spend"], models=["logistic"], calibrate=method, **small)
        assert_survives_saving(model, table, tmp_path / method)
    for name in ("supervised_only", "self_training", "label_propagation", "label_spreading"):
        model = train(unlabelled, target="churn", drop=["spend"], task="semi", models=[name], **small)
        assert model.result["chosen"] == name
        assert_survives_saving(model, table, tmp_path / name)
    numbers = table[["spend"]].assign(b=np.arange(len(table)) % 7 / 7)
    for task, name in (
        ("cluster", "kmeans"),
        ("cluster", "gaussian_mixture"),
        ("anomaly", "isolation_forest"),
        ("anomaly", "local_outlier_factor"),
        ("anomaly", "largest_z"),
    ):
        assert_survives_saving(train(numbers, task=task, models=[name], max_clusters=2), numbers, tmp_path / name)
    assert_survives_saving(train(numbers, task="reduce"), numbers, tmp_path / "pca")


@pytest.fixture
def saved(tmp_path, table):
    return train(table, target="churn", drop=["spend"], **FAST | {"models": ["logistic"]}).save(tmp_path / "model")


def reseal(folder):
    """What an attacker would do: replace the model and fix the checksum."""
    meta = json.loads((folder / "meta.json").read_text())
    meta["model_sha256"] = file_sha256(folder / "model.skops")
    (folder / "meta.json").write_text(json.dumps(meta))


def test_damaged_model_is_refused(saved):
    with open(saved / "model.skops", "ab") as f:
        f.write(b"x")
    with pytest.raises(UserError, match="does not match the checksum"):
        load(saved)


def test_other_folders_are_never_overwritten(tmp_path, capsys):
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "cat.jpg").write_text("x")
    write_table(customers(), tmp_path / "d.csv")
    argv = [
        "train",
        "--data",
        str(tmp_path / "d.csv"),
        "--target",
        "churn",
        "--out",
        str(tmp_path / "photos"),
        "--force",
    ]
    assert main(argv) == 2
    assert "is not a model folder" in capsys.readouterr().err


def test_failed_save_leaves_nothing_behind(tmp_path, saved):
    model = load(saved)
    model.meta["seed"] = object()  # cannot be written as JSON
    with pytest.raises(TypeError):
        model.save(tmp_path / "half")
    assert not (tmp_path / "half").exists() and not list(tmp_path.glob(".mlyd-*"))


class Marker:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (open, (self.path, "w"))


def test_pickle_disguised_as_a_model_never_runs(saved, tmp_path):
    marker = tmp_path / "ran"
    (saved / "model.skops").write_bytes(pickle.dumps(Marker(str(marker))))
    reseal(saved)
    with pytest.raises(UserError, match="could not be read safely"):
        load(saved)
    assert not marker.exists()


def test_model_with_a_foreign_function_is_refused(saved):
    skops.io.dump(Pipeline([("evil", FunctionTransformer(subprocess.run))]), saved / "model.skops")
    reseal(saved)
    with pytest.raises(UserError, match="Refusing to load"):
        load(saved)


def test_formulas_in_exported_text_are_defused(tmp_path):
    cells = ["=1+1", "+cmd", "-2+3", "@SUM(A1)", "\t=1", "  =1", "-5", "plain", 'a"b,=c']
    write_table(pd.DataFrame({"=name": cells, "n": np.arange(len(cells)) - 4}), tmp_path / "o.csv")
    back = pd.read_csv(tmp_path / "o.csv", dtype=str)
    assert list(back) == ["'=name", "n"]
    assert list(back["'=name"]) == [
        "'=1+1",
        "'+cmd",
        "'-2+3",
        "'@SUM(A1)",
        "'\t=1",
        "'  =1",
        "-5",
        "plain",
        'a"b,=c',
    ]
    assert back["n"][0] == "-4"


def test_predicted_class_names_are_defused(tmp_path, table):
    table["churn"] = table["churn"].replace({"yes": "=HYPERLINK(1)"})
    model = train(table, target="churn", drop=["spend"], **FAST | {"models": ["logistic"]})
    write_table(predict(model, table)[0], tmp_path / "p.csv")
    text = (tmp_path / "p.csv").read_text()
    assert "'=HYPERLINK(1)" in text and "\n=HYPERLINK" not in text


def test_names_from_the_file_cannot_inject_markup_or_escape_codes(table):
    table = table.rename(columns={"age": "<script>|x\x1b[31m"})
    text = train(
        table, target="churn", drop=["spend", "<script>|x\x1b[31m"], **FAST | {"models": ["logistic"]}
    ).report()
    assert "<script>" not in text.replace("\\<script\\>", "") and "\x1b" not in text


def test_lags_look_up_time_not_row_position():
    df = pd.DataFrame({"t": ["2024-01-01", "2024-01-02", "2024-01-04"], "y": [1.0, 2.0, 4.0]})
    out = lag_features(df, "t", "y", ["1D", "2D"])
    np.testing.assert_array_equal(out["y_lag_1D"], [np.nan, 1.0, np.nan])
    np.testing.assert_array_equal(out["y_lag_2D"], [np.nan, np.nan, 2.0])
    with pytest.raises(UserError, match="must be positive"):
        lag_features(df, "t", "y", ["-1D"])
    with pytest.raises(UserError, match="--group"):
        lag_features(pd.concat([df, df]), "t", "y", ["1D"])


def test_module_entry_point():
    done = subprocess.run([sys.executable, "-m", "mlyd.cli", "--help"], capture_output=True, text=True, check=True)
    assert "evaluate" in done.stdout
