"""Download the use-case datasets, verify them and write tidy CSV files to data/.

    uv run python scripts/get_data.py churn      # one dataset
    uv run python scripts/get_data.py all        # every dataset (about 5 MB of downloads)

Each download goes to its own folder, data/raw/<name>/. The checksum is taken of the file inside
the archive, because the archive server may re-create the zip around unchanged contents.
"""

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UCI = "https://archive.ics.uci.edu/static/public"
MAX_BYTES = 50_000_000


@dataclass(frozen=True)
class Source:
    url: str
    files: dict[str, str]  # file inside the archive -> sha256 ("" is the download itself)
    build: Callable[[dict[str, bytes]], dict[str, pd.DataFrame]]


def tidy(name: str) -> str:
    return "_".join(name.lower().split())


def csv(raw: bytes, **options) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), **options)


def churn(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    return {"churn": csv(raw["Customer Churn.csv"]).rename(columns=tidy)}


def house_prices(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    df = csv(raw[""])
    df.columns = [
        "no",
        "transaction_date",
        "house_age",
        "distance_to_mrt",
        "convenience_stores",
        "latitude",
        "longitude",
        "price_per_unit_area",
    ]
    df["location"] = df["latitude"].astype(str) + "_" + df["longitude"].astype(str)
    return {"house_prices": df}


def wholesale(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    return {"wholesale": csv(raw["Wholesale customers data.csv"]).rename(columns=tidy)}


def shuttle(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    names = ["time", *[f"sensor_{i}" for i in range(1, 9)], "state"]
    df = csv(raw["shuttle.tst"], sep=" ", header=None, names=names)
    # Class 1 (Rad Flow) is normal operation. Class 4 (High) is too common to call an anomaly, and the
    # usual benchmark leaves it out. The rows are already shuffled, so "time" cannot be used as a clock.
    df = df[df["state"] != 4].reset_index(drop=True)
    df["fault"] = np.where(df.pop("state") == 1, "no", "yes")
    return {"shuttle": df}


def secom(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    df = csv(raw["secom.data"], sep=" ", header=None)
    df.columns = [f"sensor_{i}" for i in range(df.shape[1])]
    labels = csv(raw["secom_labels.data"], sep=" ", header=None, names=["result", "tested_at"])
    tested = pd.to_datetime(labels["tested_at"], format="%d/%m/%Y %H:%M:%S")
    extra = {
        "tested_at": tested.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "failed": np.where(labels["result"] == 1, "yes", "no"),
    }
    return {"secom": pd.concat([df, pd.DataFrame(extra)], axis=1)}


def sms(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    lines = raw["SMSSpamCollection"].decode("utf-8").splitlines()
    df = pd.DataFrame([line.split("\t", 1) for line in lines], columns=["label", "message"])
    # A realistic small project: 100 labelled messages, thousands without a label, and a separate
    # labelled file to check the result. Repeated messages never sit on both sides.
    unique = df.drop_duplicates("message").sample(frac=1, random_state=0).reset_index(drop=True)
    fresh, pool = unique[:1500], unique[1500:].copy()
    pool["label"] = pool["label"].where(np.arange(len(pool)) < 100, None)
    return {"sms": df, "sms_few_labels": pool, "sms_new": fresh}


def bikes(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    df = csv(raw["hour.csv"])
    hour = pd.to_timedelta(df["hr"], unit="h")
    df.insert(0, "timestamp", (pd.to_datetime(df.pop("dteday")) + hour).dt.strftime("%Y-%m-%d %H:%M"))
    return {"bikes": df.drop(columns="instant")}


def bank(raw: dict[str, bytes]) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(io.BytesIO(raw["bank.zip"])) as inner:
        return {"bank": csv(inner.read("bank-full.csv"), sep=";")}


SOURCES = {
    "churn": Source(
        f"{UCI}/563/iranian+churn+dataset.zip",
        {"Customer Churn.csv": "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"},
        churn,
    ),
    "house_prices": Source(
        f"{UCI}/477/data.csv",
        {"": "0730a5687ec285a3c2f9921a808855bd1bde21fc53e6377561cbdce2dda9cbb1"},
        house_prices,
    ),
    "wholesale": Source(
        f"{UCI}/292/wholesale+customers.zip",
        {"Wholesale customers data.csv": "c3d018c643565b85cee733c4a2ac76dd76e080e857cb23f0ccfcc2e15a6c17ef"},
        wholesale,
    ),
    "shuttle": Source(
        f"{UCI}/148/statlog+shuttle.zip",
        {"shuttle.tst": "f776934a628d9b94c482cb058a76ddaa63823e0f74aec065813c9dff3b89d661"},
        shuttle,
    ),
    "secom": Source(
        f"{UCI}/179/secom.zip",
        {
            "secom.data": "20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c",
            "secom_labels.data": "126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03",
        },
        secom,
    ),
    "sms": Source(
        f"{UCI}/228/sms+spam+collection.zip",
        {"SMSSpamCollection": "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"},
        sms,
    ),
    "bikes": Source(
        f"{UCI}/275/bike+sharing+dataset.zip",
        {"hour.csv": "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"},
        bikes,
    ),
    "bank": Source(
        f"{UCI}/222/bank+marketing.zip",
        {"bank.zip": "99d7e8eb12401ed278b793984423915411ea8df099e1795f9fefe254f513fe5e"},
        bank,
    ),
}


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ml-on-your-data/0.1"})
    with urllib.request.urlopen(request, timeout=300) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise SystemExit(f"{url} is larger than expected. Stopped.")
    return body


def read_verified(source: Source, body: bytes) -> dict[str, bytes]:
    """The wanted files, read in memory by exact name. Nothing is extracted by path from the archive."""
    out = {}
    for name, expected in source.files.items():
        if name:
            with zipfile.ZipFile(io.BytesIO(body)) as archive:
                if archive.getinfo(name).file_size > MAX_BYTES:
                    raise SystemExit(f"{name} is larger than expected. Stopped.")
                content = archive.read(name)
        else:
            content = body
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise SystemExit(f"Checksum mismatch for {name or source.url}: expected {expected}, got {actual}.")
        out[name] = content
    return out


def fetch(name: str) -> None:
    source = SOURCES[name]
    folder = DATA / "raw" / name
    saved = folder / "download"
    if not saved.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"{name}: downloading {source.url}")
        body = download(source.url)
        files = read_verified(source, body)
        saved.write_bytes(body)
    else:
        files = read_verified(source, saved.read_bytes())
    for table, df in source.build(files).items():
        path = DATA / f"{table}.csv"
        df.to_csv(path, index=False)
        print(f"{name}: checksum ok, wrote {path.relative_to(ROOT)} ({len(df)} rows, {df.shape[1]} columns)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify the use-case datasets.")
    parser.add_argument("name", nargs="+", choices=[*SOURCES, "all"])
    names = parser.parse_args().name
    for name in SOURCES if "all" in names else names:
        fetch(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
