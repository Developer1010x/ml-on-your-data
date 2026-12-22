"""Save and load a trained model as a folder: model.skops, meta.json and report.md.

skops rebuilds scikit-learn objects from a description instead of running a pickle. Types it does
not already trust must be on the short list below, otherwise loading stops.
"""

import json
import os
import platform
import tempfile
import warnings
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import skops.io

from mlyd.errors import UserError
from mlyd.io import clean, file_sha256

FORMAT = 1
PACKAGES = ("scikit-learn", "numpy", "scipy", "pandas", "skops")
# Collected by saving every kind of model this package can produce. All are data holders, none runs
# code from the file. Several are compiled tree structures that trust their arrays, so a crafted file
# could still crash the process: only load models from people you trust.
ALLOWED_TYPES = frozenset(
    {
        "mlyd.features.AnomalyScore",
        "mlyd.features.LargestZ",
        "mlyd.features.UnitTargetEncoder",
        "mlyd.split.Folds",
        "numpy.dtype",
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        "sklearn.metrics._dist_metrics.EuclideanDistance64",
        "sklearn.neighbors._kd_tree.KDTree",
        "sklearn.tree._tree.Tree",
        "sklearn.utils._bunch.Bunch",
    }
)


def check_folder(folder: str | Path, force: bool) -> Path:
    """Refuse to overwrite anything except, with force, an earlier model."""
    folder = Path(folder)
    if folder.exists():
        if not folder.is_dir() or (any(folder.iterdir()) and not (folder / "meta.json").exists()):
            raise UserError(f"{folder} exists and is not a model folder. Choose another --out.")
        if (folder / "meta.json").exists() and not force:
            raise UserError(f"{folder} already holds a model. Use --force to replace it, or choose another --out.")
    return folder


def save(model, meta: dict, report: str, folder: str | Path, force: bool = False) -> Path:
    folder = check_folder(folder, force)
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Write everything to a temporary folder first, so that a failure never leaves half a model behind.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".mlyd-") as name:
        draft = Path(name)
        skops.io.dump(model, draft / "model.skops")
        head = {
            "format": FORMAT,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "versions": {name: version(name) for name in PACKAGES} | {"mlyd": version("ml-on-your-data")},
            "model_sha256": file_sha256(draft / "model.skops"),
        }
        (draft / "meta.json").write_text(json.dumps(head | meta, indent=2) + "\n", encoding="utf-8")
        (draft / "report.md").write_text(report, encoding="utf-8")
        folder.mkdir(exist_ok=True)
        for file in ("model.skops", "report.md", "meta.json"):
            os.replace(draft / file, folder / file)
    return folder


def load(folder: str | Path) -> tuple[object, dict]:
    folder = Path(folder)
    if not (folder / "meta.json").is_file() or not (folder / "model.skops").is_file():
        raise UserError(f"{folder} is not a model folder. It must hold meta.json and model.skops.")
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise UserError(f"{folder / 'meta.json'} is damaged.") from err
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise UserError("This model folder was written by an incompatible version of mlyd.")
    if meta.get("model_sha256") != file_sha256(folder / "model.skops"):
        raise UserError("model.skops does not match the checksum in meta.json. The folder is damaged or was edited.")
    try:
        unknown = set(skops.io.get_untrusted_types(file=folder / "model.skops")) - ALLOWED_TYPES
    except Exception as err:  # skops raises many types on malformed files
        raise UserError(f"model.skops could not be read safely: {clean(err, 200)}") from err
    if unknown:
        raise UserError(
            "Refusing to load this model: it contains types that mlyd does not create: "
            + ", ".join(sorted(clean(t) for t in unknown))
        )
    trained = meta["versions"].get("scikit-learn")
    if trained != version("scikit-learn"):
        warnings.warn(
            f"This model was trained with scikit-learn {clean(trained)}, but {version('scikit-learn')} is "
            "installed. Results may differ. Retrain, or install the original version.",
            stacklevel=2,
        )
    return skops.io.load(folder / "model.skops", trusted=sorted(ALLOWED_TYPES)), meta
