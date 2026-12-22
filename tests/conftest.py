import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("KMP_BLOCKTIME", "0")  # idle OpenMP threads sleep instead of spinning

import numpy as np
import pandas as pd
import pytest

FAST = {"folds": 3, "bootstrap": 100, "models": ["logistic", "boosting_small"]}


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def customers(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """A small table with every column kind and a real, noisy signal."""
    rng = np.random.default_rng(seed)
    age = rng.normal(40, 10, n)
    plan = rng.choice(["basic", "plus", "pro"], n)
    signal = (age - 40) / 10 + (plan == "pro") * 1.5 + rng.normal(0, 0.7, n)
    return pd.DataFrame(
        {
            "customer_id": [f"c{i:05d}" for i in range(n)],
            "age": np.where(rng.random(n) < 0.05, np.nan, age),
            "plan": plan,
            "joined": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "spend": signal * 10 + 100,
            "churn": np.where(signal > 1.0, "yes", "no"),
        }
    )


@pytest.fixture
def table():
    return customers()
