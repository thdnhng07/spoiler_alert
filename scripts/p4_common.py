"""Shared loading for the P4 scripts: the frozen samples, checked against the split hash."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.features.baselines import clean_texts  # noqa: E402
from spoiler_shield.runinfo import display_path, resolve_path  # noqa: E402

COLUMNS = ["sentence_id", "review_id", "work_id", "user_id", "sentence_index", "n_sentences",
           "rel_position", "text", "tag", "split_hash"]


def paths(cfg: dict) -> tuple[dict[str, Path], dict[str, Path]]:
    inputs = {k: resolve_path(v) for k, v in cfg["inputs"].items()}
    outputs = {k: resolve_path(v) for k, v in cfg["outputs"].items()}
    return inputs, outputs


def load_sample(inputs: dict[str, Path], name: str) -> pd.DataFrame:
    """A P2 sample with cleaned text. Test rows lose their tags here, so nothing can read them."""
    path = inputs[name]
    if not path.exists():
        raise SystemExit(f"run scripts/p2_splits.py first; missing {display_path(path)}")
    split_hash = json.loads(inputs["split_manifest"].read_text(encoding="utf-8"))["split_hash"]
    df = pd.read_parquet(path, columns=COLUMNS)
    if set(df["split_hash"]) != {split_hash}:
        raise SystemExit(f"{display_path(path)} does not carry the frozen split hash; rerun P2")
    df["text"] = clean_texts(df["text"])
    if name == "test":
        df = df.drop(columns="tag")
    return df.drop(columns="split_hash").reset_index(drop=True)
