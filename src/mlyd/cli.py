"""The `mlyd` command."""

import argparse
import dataclasses
import json
import sys
import warnings

from mlyd import api, bundle, report
from mlyd.config import HYBRID, TASKS, Config
from mlyd.errors import UserError
from mlyd.io import write_table

HELP = {
    "target": "column to predict",
    "task": f"one of {', '.join(TASKS)} (default: decided from the target)",
    "positive": "two classes: the class of interest (default: the rarer one)",
    "drop": "columns to ignore",
    "keep": "columns to use even though they look like IDs",
    "categorical": "number columns that are really codes",
    "text": "columns to treat as free text",
    "log1p": "skewed number columns to put on a log scale",
    "group": "column whose rows must stay together, for example customer_id",
    "time": "column that orders the rows; trains on the past and tests on the future",
    "gap": "time split: timestamps to skip between training and test",
    "test_size": "share held out for the final test (default 0.2)",
    "folds": "cross-validation folds (default 5)",
    "duplicates": "together (default), keep or drop",
    "missing_target": "error (default) or drop",
    "models": "only try these models",
    "hybrid": f"add hybrid candidates: {', '.join(HYBRID)}",
    "metric": "score used to choose the model",
    "calibrate": "sigmoid or isotonic: calibrate probabilities",
    "threshold": "two classes: probability cut-off, or f1 to tune it",
    "naive_column": "regression: column that is already a forecast, as an extra baseline",
    "refit_all": "refit the chosen model on all rows before saving",
    "label_budget": "compare --task semi: how many labels to pretend to have",
    "repeats": "compare --task semi: random label draws per budget (default 10)",
    "max_clusters": "largest number of clusters to try (default 8)",
    "components": "reduce: number of components, or share of variance to keep (default 0.9)",
    "label_column": "anomaly: known labels, used only for scoring",
    "contamination": "anomaly: share of rows to flag (default 0.01)",
    "seed": "random seed (default 0)",
    "n_jobs": "CPU threads (default 2)",
    "bootstrap": "resamples for confidence intervals (default 500)",
}


def threshold(text: str) -> float | str:
    return text if text == "f1" else float(text)


def add_settings(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", help="CSV or Parquet file")
    parser.add_argument("--config", help="YAML file with the same settings as the flags")
    for f in dataclasses.fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            parser.add_argument(flag, action="store_true", default=None, help=HELP[f.name])
        elif f.default_factory is list:
            kind = int if f.name == "label_budget" else str
            parser.add_argument(flag, nargs="+", type=kind, metavar="X", help=HELP[f.name])
        else:
            kind = threshold if f.name == "threshold" else f.type if f.type in (int, float) else str
            parser.add_argument(flag, type=kind, metavar="X", help=HELP[f.name])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlyd", description="Train an honest model on your own table.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("check", "report problems in the data before training"),
        ("train", "choose, test and save a model"),
        ("compare", "compare candidates without touching the test rows or saving"),
    ):
        command = commands.add_parser(name, help=text)
        add_settings(command)
        if name == "train":
            command.add_argument("--out", default="model", help="folder for the model (default: model)")
            command.add_argument("--force", action="store_true", help="replace an existing model folder")
        command.add_argument("--json", action="store_true", help="print the full result as JSON")
    command = commands.add_parser("evaluate", help="score a saved model on new labelled rows")
    command.add_argument("--model", required=True)
    command.add_argument("--data", required=True)
    command.add_argument("--json", action="store_true")
    command = commands.add_parser("predict", help="predict new rows")
    command.add_argument("--model", required=True)
    command.add_argument("--data", required=True)
    command.add_argument("--out", required=True, help="output .csv or .parquet")
    command.add_argument("--keep", nargs="+", default=[], help="input columns to copy to the output, such as an ID")
    command = commands.add_parser("lags", help="add past values of a column, for forecasting")
    command.add_argument("--data", required=True)
    command.add_argument("--time", required=True)
    command.add_argument("--column", required=True)
    command.add_argument("--lags", nargs="+", required=True, help="for example 24h 7D")
    command.add_argument("--group", help="column that tells several series apart")
    command.add_argument("--out", required=True)
    return parser


def run(args: argparse.Namespace) -> None:
    options = vars(args)
    if args.command == "predict":
        table, notes = api.predict(args.model, args.data, args.keep)
        write_table(table, args.out)
        for note in notes:
            print(f"Note: {note}")
        print(f"Wrote {len(table)} predictions to {args.out}")
        return
    if args.command == "lags":
        table = api.lag_features(args.data, args.time, args.column, args.lags, args.group)
        write_table(table, args.out)
        print(f"Wrote {len(table)} rows to {args.out}")
        return
    if args.command == "evaluate":
        result = api.evaluate(args.model, args.data)
        print(json.dumps(result, indent=2) if args.json else report.render(result, "Evaluation"))
        return
    settings = {f.name: options[f.name] for f in dataclasses.fields(Config)}
    if args.command == "check":
        result = api.check(args.data, args.config, **settings)
        print(json.dumps(result, indent=2) if args.json else report.check_text(result))
    elif args.command == "compare":
        result = api.compare(args.data, args.config, **settings)
        print(json.dumps(result, indent=2) if args.json else report.render(result, "Comparison"))
    else:
        folder = bundle.check_folder(args.out, args.force)  # complain before the slow part, not after it
        model = api.train(args.data, args.config, **settings)
        model.save(folder, args.force)
        print(json.dumps(model.meta, indent=2) if args.json else model.report())
        print(f"Saved to {folder}/ (model.skops, meta.json, report.md)", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    warnings.showwarning = lambda message, *rest, **_: print(f"Warning: {message}", file=sys.stderr)
    try:
        run(args)
    except UserError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
