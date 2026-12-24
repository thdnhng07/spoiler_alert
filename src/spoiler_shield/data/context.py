"""P3: ±1 context windows, the ±2 annotation view, the evaluation flags, and the model input.

The specification is docs/p3-context-windows.md. `assemble` is the only way to build a P6 input:
D2 and E1 use it as it is, D1 with context=False.
"""
from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import pandas as pd

from spoiler_shield.data.markup import SITE_MARKUP
from spoiler_shield.data.spacing import SPACING_TRACE, clean_spacing
from spoiler_shield.data.splits import SPLITS, LeakageError

# Raise it when the template or the token budget changes: scores from older inputs are then stale.
TEMPLATE_VERSION = 1
MAX_LENGTH = 128
ENCODER_LIMIT = 512
N_SPECIAL = 4  # [CLS] left [SEP] target [SEP] right [SEP]

CONTEXT_COLUMNS = ["sentence_id", "review_id", "split", "sentence_index", "n_sentences", "left",
                   "target", "right", "has_left", "has_right", "tag", "split_hash"]
VIEW_COLUMNS = ["sentence_id", "work_id", "left2", "left1", "target", "right1", "right2"]
FLAG_COLUMNS = ["position", "tag_run"]


def build_windows(sentences: pd.DataFrame, split: str, split_hash: str,
                  frozen_reviews: Iterable[str]) -> pd.DataFrame:
    """One row per sentence of a P2 split table, with its neighbours, flags and cleaned text.

    Stops unless the table is exactly the frozen sample, with every review complete. Its sentence
    order is then P1's, so the neighbours are too.
    """
    if split not in SPLITS or set(sentences["split"]) != {split}:
        raise LeakageError(f"expected only {split!r} sentences from one of {SPLITS}")
    if set(sentences["split_hash"]) != {split_hash}:
        raise LeakageError(f"{split}: the table does not carry the frozen split hash; rerun P2")
    if set(sentences["review_id"]) != set(frozen_reviews):
        raise LeakageError(f"{split}: the reviews differ from the frozen sample; rerun P2")

    df = sentences.sort_values(["review_id", "sentence_index"], ignore_index=True)
    reviews = df.groupby("review_id", sort=False)
    if ((df["sentence_index"] != reviews.cumcount()).any()
            or (df["n_sentences"] != reviews["review_id"].transform("size")).any()):
        raise ValueError(f"{split}: some reviews are incomplete")

    df["target"] = df["text"].map(clean_spacing)
    if (df["target"] == "").any():
        raise ValueError(f"{split}: an empty sentence would read as the edge of a review")
    for name, pattern in (("site markup", SITE_MARKUP), ("a spacing trace", SPACING_TRACE)):
        if df["target"].map(lambda s: pattern.search(s) is not None).any():
            raise LeakageError(f"{split}: {name} is left in the text")

    target = df.groupby("review_id", sort=False)["target"]
    for name, step in (("left2", 2), ("left1", 1), ("right1", -1), ("right2", -2)):
        df[name] = target.shift(step).fillna("")
    df["left"], df["right"] = df["left1"], df["right1"]
    df["has_left"], df["has_right"] = df["left"] != "", df["right"] != ""

    df["position"] = np.select([~df["has_left"] & ~df["has_right"], ~df["has_left"],
                                ~df["has_right"]], ["only", "first", "last"], "middle")
    after_tagged = reviews["tag"].shift(1).fillna(0) == 1
    df["tag_run"] = np.select([df["tag"] == 0, after_tagged], ["untagged", "inside"], "start")
    return df


def add_flags(evaluation: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """P2's evaluation table with both flags; a rerun replaces the old ones."""
    flags = windows.set_index("sentence_id")[FLAG_COLUMNS]
    if len(evaluation) != len(flags) or set(evaluation["sentence_id"]) != set(flags.index):
        raise ValueError("the evaluation table and the windows hold different sentences; rerun P2")
    return evaluation.drop(columns=FLAG_COLUMNS, errors="ignore").join(
        flags, on="sentence_id", validate="one_to_one")


def content_hash(df: pd.DataFrame) -> str:
    """SHA-256 of the rows; Parquet bytes differ between library versions."""
    return hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def fit(n_left: int, n_target: int, n_right: int) -> tuple[int, int]:
    """How many tokens of each neighbour to keep. The target always goes in whole."""
    if n_target + N_SPECIAL > ENCODER_LIMIT:
        raise ValueError(f"a target of {n_target} tokens is over the encoder's limit")
    room = max(MAX_LENGTH - N_SPECIAL - n_target, 0)
    left = min(n_left, max(room // 2, room - n_right))
    return left, min(n_right, room - left)


def assemble(tokenizer, windows: pd.DataFrame, context: bool = True) -> pd.DataFrame:
    """Unpadded model inputs for rows with left, target and right. context=False gives D1.

    Returns input_ids, the target's token span [target_start, target_end), and how many tokens
    each neighbour lost.
    """
    def ids(column: str) -> list[list[int]]:
        return tokenizer(windows[column].tolist(), add_special_tokens=False)["input_ids"]

    targets = ids("target")
    blank = [[]] * len(targets)
    cls, sep = [tokenizer.cls_token_id], [tokenizer.sep_token_id]
    rows = []
    for left, target, right in zip(ids("left") if context else blank, targets,
                                   ids("right") if context else blank):
        keep_left, keep_right = fit(len(left), len(target), len(right))
        kept = left[len(left) - keep_left:]
        start = len(kept) + 2
        rows.append((cls + kept + sep + target + sep + right[:keep_right] + sep,
                     start, start + len(target), len(left) - keep_left, len(right) - keep_right))
    return pd.DataFrame(rows, index=windows.index, columns=[
        "input_ids", "target_start", "target_end", "left_lost", "right_lost"])


def truncation_report(windows: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Lengths and lost neighbour text, for one split and tokenizer: overall, by tag, by position."""
    length = inputs["input_ids"].map(len)
    left, right = inputs["left_lost"] > 0, inputs["right_lost"] > 0
    n_target = inputs["target_end"] - inputs["target_start"]
    d = pd.DataFrame({
        "all": "all", "tag": windows["tag"].astype(str), "position": windows["position"],
        "length": length, "left_cut": left, "right_cut": right, "both_cut": left & right,
        "any_cut": left | right,
        "neighbour_dropped": (left & (inputs["target_start"] == 2))
        | (right & (inputs["target_end"] + 2 == length)),
        "target": n_target, "overlength": n_target + N_SPECIAL > MAX_LENGTH})
    rows = []
    for by in ("all", "tag", "position"):
        for group, g in d.groupby(by):
            rows.append({
                "by": by, "group": group, "windows": len(g),
                **{f"p{q}": int(g["length"].quantile(q / 100, interpolation="higher"))
                   for q in (50, 90, 95, 99)},
                "max": g["length"].max(),
                **{f"{c}_pct": round(100 * g[c].mean(), 4) for c in
                   ("left_cut", "right_cut", "both_cut", "any_cut", "neighbour_dropped")},
                "longest_target": g["target"].max(), "overlength_targets": g["overlength"].sum()})
    return pd.DataFrame(rows)


def context_report(windows: pd.DataFrame) -> pd.DataFrame:
    """Tag runs, review edges, reviewers' own warnings and the clean-up, for one split."""
    d = windows
    previous = d.groupby("review_id", sort=False)["tag"].shift(1)
    warned = (d["left"] + " " + d["right"]).str.contains("spoiler", case=False, regex=False)
    changed = d["target"] != d["text"]
    first = d["sentence_index"] == 0
    tagged = d["tag"] == 1
    measures = [  # name, sentences counted, out of
        ("tagged", tagged, d["tag"] >= 0),
        ("tagged | previous tagged", tagged, previous == 1),
        ("tagged | previous untagged", tagged, previous == 0),
        ("starts a run | tagged", d["tag_run"] == "start", tagged),
        ("single-sentence reviews", d["n_sentences"] == 1, first),
        *((f"tagged | position {p}", tagged, d["position"] == p)
          for p in ("first", "middle", "last", "only")),
        *((f"{name} | {group}", mask, d["tag"] == t)
          for name, mask in (("'spoiler' in a neighbour", warned), ("spacing cleaned", changed))
          for group, t in (("tagged", 1), ("untagged", 0))),
    ]
    return pd.DataFrame([{"measure": name, "count": int((hit & base).sum()), "of": int(base.sum()),
                          "pct": round(100 * (hit & base).sum() / max(base.sum(), 1), 4)}
                         for name, hit, base in measures])
