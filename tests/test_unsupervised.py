import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from mlyd import compare, evaluate, predict, train


def blobs(n: int = 300) -> pd.DataFrame:
    X, _ = make_blobs(n, centers=[[0, 0, 0], [6, 6, 0], [0, 6, 6]], random_state=0)
    return pd.DataFrame(X, columns=["a", "b", "c"])


def test_real_clusters_are_found_and_described():
    model = train(blobs(), task="cluster", max_clusters=5)
    result = model.result
    assert result["chosen"].endswith("k=3")
    assert "evidence of structure, not proof" in result["verdict"]
    assert sum(p["rows"] for p in result["profile"]) == 300
    assert "hdbscan" in [r["model"] for r in result["candidates"]]
    out, _ = predict(model, blobs())
    assert out["cluster"].nunique() == 3


def test_structureless_data_gets_a_warning():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(300, 5)), columns=list("abcde"))
    assert "WARNING" in train(X, task="cluster", max_clusters=4, models=["kmeans"]).result["verdict"]


def test_reduce_keeps_the_variance_it_promises(tmp_path):
    rng = np.random.default_rng(0)
    hidden = rng.normal(size=(300, 4))
    mixing = np.linalg.qr(rng.normal(size=(8, 4)))[0].T
    X = pd.DataFrame(hidden @ mixing + rng.normal(0, 0.02, (300, 8))).add_prefix("f")
    model = train(X, task="reduce", components=0.95)
    assert model.result["chosen"] == "pca with 4 components"
    assert model.result["stability"] > 0.95
    out, _ = predict(model, X)
    assert list(out) == [f"component_{i}" for i in range(1, 5)]
    model.save(tmp_path / "m")


def anomalies(seed: int = 0, n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    bad = np.arange(n) % 20 == 0
    X.loc[bad] += 5
    return X.assign(fault=np.where(bad, "yes", "no"))


def test_anomalies_are_ranked_and_labels_are_only_used_for_scoring():
    df = anomalies()
    options = {"task": "anomaly", "contamination": 0.05, "bootstrap": 100}
    model = train(df, label_column="fault", **options)
    assert model.result["test"]["scores"]["isolation_forest"]["roc_auc"] > 0.95
    assert "fault" not in [c["name"] for c in model.result["schema"]]
    blind = train(df.drop(columns="fault"), **options)
    assert blind.result["score_threshold"] == model.result["score_threshold"]
    assert "No labels were given" in blind.result["verdict"]
    assert evaluate(model, anomalies(1))["test"]["scores"]["isolation_forest"]["roc_auc"] > 0.95


def test_useless_detector_is_called_useless():
    df = anomalies()
    df["fault"] = np.random.default_rng(3).permutation(df["fault"])
    result = compare(df, task="anomaly", label_column="fault", bootstrap=100)
    assert "WARNING" in result["verdict"]


def test_detector_that_ranks_backwards_is_called_worse_than_guessing():
    df = anomalies()
    df["fault"] = np.where(df[list("abcd")].abs().max(axis=1) < 0.8, "yes", "no")  # the most ordinary rows
    result = compare(df, task="anomaly", label_column="fault", positive="yes", bootstrap=100)
    assert "worse than guessing" in result["verdict"]
