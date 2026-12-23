"""Read and write pipeline tables: Parquet, CSV or JSON Lines, chosen by file extension.

ID columns are always read as strings, so IDs such as '0123' or very long integers survive.
Tables holding review text (annotation items, context windows) belong in the gitignored data/
folder; tables in audit/ and results/ hold IDs, labels and numbers only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

ID_COLUMNS = frozenset({
    "sentence_id", "item_id", "review_id", "work_id", "book_id", "user_id", "annotator", "model",
})


def _ids_as_str(df: pd.DataFrame) -> pd.DataFrame:
    for col in ID_COLUMNS.intersection(df.columns):
        df[col] = df[col].astype(str)
    return df


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        header = pd.read_csv(path, nrows=0).columns
        df = pd.read_csv(path, dtype={c: str for c in header if c in ID_COLUMNS})
    elif suffix in (".jsonl", ".json"):
        df = pd.read_json(path, lines=True, dtype=False)  # no type or date guessing
    else:
        raise ValueError(f"{path}: unsupported table format {suffix!r} (use .parquet, .csv or .jsonl)")
    return _ids_as_str(df)


def read_tables(paths: Iterable[str | Path]) -> pd.DataFrame:
    paths = list(paths)
    if not paths:
        raise FileNotFoundError("no input tables matched")
    return pd.concat([read_table(p) for p in paths], ignore_index=True)


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in (".jsonl", ".json"):
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    else:
        raise ValueError(f"{path}: unsupported table format {suffix!r}")
