"""Bring a table, train a sensible model, and get an honest report."""

from mlyd.api import Model, check, compare, evaluate, lag_features, load, predict, train
from mlyd.errors import UserError

__all__ = ["Model", "UserError", "check", "compare", "evaluate", "lag_features", "load", "predict", "train"]
