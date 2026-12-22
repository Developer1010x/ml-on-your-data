"""Settings. Every field can come from a YAML file, a command-line flag or a keyword argument."""

import dataclasses
import difflib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from mlyd.errors import UserError

TASKS = ("auto", "classification", "regression", "semi", "cluster", "reduce", "anomaly")
HYBRID = ("cluster", "anomaly", "stack")


@dataclass
class Config:
    # what to learn
    target: str | None = None
    task: str = "auto"
    positive: str | None = None  # binary classification: the class of interest; default is the rarer one
    # columns
    drop: list[str] = field(default_factory=list)
    keep: list[str] = field(default_factory=list)  # keep columns that would be dropped as IDs
    categorical: list[str] = field(default_factory=list)  # numeric codes that are really categories
    text: list[str] = field(default_factory=list)
    log1p: list[str] = field(default_factory=list)
    # how to split
    group: str | None = None
    time: str | None = None
    gap: int = 0  # time split: distinct timestamps skipped between training and scoring
    test_size: float = 0.2
    folds: int = 5
    duplicates: str = "together"  # together, keep or drop
    missing_target: str = "error"  # error or drop
    # what to try
    models: list[str] = field(default_factory=list)
    hybrid: list[str] = field(default_factory=list)
    metric: str | None = None
    calibrate: str | None = None  # sigmoid or isotonic
    threshold: float | str = 0.5  # a number, or "f1" to tune it on out-of-fold predictions
    naive_column: str | None = None  # regression: a column that is itself a forecast, used as a baseline
    refit_all: bool = False
    # semi-supervised simulation (compare only)
    label_budget: list[int] = field(default_factory=list)
    repeats: int = 10
    # unsupervised
    max_clusters: int = 8
    components: float = 0.9  # reduce: a count (>=1) or a share of variance (<1)
    label_column: str | None = None  # anomaly: known labels, used only for scoring
    contamination: float = 0.01  # anomaly: share of rows to flag
    # running
    seed: int = 0
    n_jobs: int = 2
    bootstrap: int = 500

    def __post_init__(self) -> None:
        def one_of(name: str, allowed: tuple) -> None:
            if getattr(self, name) not in allowed:
                choices = ", ".join(str(a) for a in allowed if a is not None)
                raise UserError(f"{name} must be one of: {choices}. Got {getattr(self, name)!r}.")

        def in_range(name: str, low: float, high: float) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
                raise UserError(f"{name} must be a number from {low} to {high}. Got {value!r}.")

        for f in dataclasses.fields(self):
            if f.default_factory is list:
                value = getattr(self, f.name)
                if isinstance(value, str | int):
                    value = [value]
                if not isinstance(value, list | tuple):
                    raise UserError(f"{f.name} must be a list. Got {value!r}.")
                setattr(self, f.name, list(value))
            elif f.type is int and type(getattr(self, f.name)) is not int:
                raise UserError(f"{f.name} must be a whole number. Got {getattr(self, f.name)!r}.")
        one_of("task", TASKS)
        one_of("duplicates", ("together", "keep", "drop"))
        one_of("missing_target", ("error", "drop"))
        one_of("calibrate", (None, "sigmoid", "isotonic"))
        in_range("test_size", 0.05, 0.5)
        in_range("folds", 2, 20)
        in_range("gap", 0, 10**9)
        in_range("max_clusters", 2, 50)
        in_range("contamination", 0.0001, 0.5)
        in_range("components", 0.01, 10_000)
        in_range("bootstrap", 50, 10_000)
        in_range("repeats", 2, 100)
        in_range("n_jobs", 1, 256)
        if self.threshold != "f1":
            in_range("threshold", 0.0, 1.0)
        for name in self.hybrid:
            if name not in HYBRID:
                raise UserError(f"hybrid must be chosen from: {', '.join(HYBRID)}. Got {name!r}.")
        for budget in self.label_budget:
            if type(budget) is not int or budget < 4:
                raise UserError(f"label_budget needs whole numbers of at least 4. Got {budget!r}.")
        if self.group and self.time:
            raise UserError(
                "Choose either group or time, not both. A split that respects both at once is not implemented."
            )


def suggest(name: str, options: list[str]) -> str:
    close = difflib.get_close_matches(name, options, n=3, cutoff=0.5)
    return f" Did you mean: {', '.join(close)}?" if close else ""


def make_config(path: str | Path | None = None, **overrides: object) -> tuple[Config, str | None]:
    """Merge a YAML file with overrides (overrides win). Returns the config and the YAML's data path."""
    settings: dict = {}
    data = None
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise UserError(f"No config file at {path}.")
        try:
            settings = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as err:
            raise UserError(f"{path.name} is not valid YAML: {err}") from err
        if not isinstance(settings, dict):
            raise UserError(f"{path.name} must hold 'name: value' lines.")
        data = settings.pop("data", None)
        if data is not None:
            data = str((path.parent / str(data)).resolve())
    settings |= {k: v for k, v in overrides.items() if v is not None}
    known = [f.name for f in dataclasses.fields(Config)]
    for name in settings:
        if name not in known:
            raise UserError(f"Unknown setting {name!r}.{suggest(str(name), known)}")
    return Config(**settings), data
