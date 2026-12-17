"""P8: who labels which item, and in what order.

Two modes:
  all    every annotator labels every item. Used for the pilots, where Fleiss' kappa needs the
         same items labelled by everyone.
  split  each item gets one primary annotator, with loads balanced within each block (pass the
         sample name as the block, so everyone labels a third of each sample). A share of items
         (20% in the plan) also gets a second, different annotator, for agreement and adjudication.

Each annotator's queue is shuffled with a seed, so the order says nothing about the sample or the
stratum. The output holds IDs only (item_id, annotator, role, position); the page never shows the
role, so nobody knows which of their items are double-labelled.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np
import pandas as pd

COLUMNS = ("item_id", "annotator", "role", "position")


def _check(item_ids: Sequence[str], annotators: Sequence[str]) -> tuple[list[str], list[str]]:
    ids = [str(i) for i in item_ids]
    names = [str(a) for a in annotators]
    if not ids:
        raise ValueError("no items to assign")
    if len(set(ids)) != len(ids):
        raise ValueError("item IDs must be unique")
    if not names or len(set(names)) != len(names):
        raise ValueError("annotators must be a non-empty list of unique names")
    return ids, names


def _with_positions(rows: list[tuple[str, str, str]], names: list[str],
                    rng: np.random.Generator) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["item_id", "annotator", "role"])
    parts = []
    for name in names:
        mine = df[df["annotator"] == name]
        mine = mine.iloc[rng.permutation(len(mine))].copy()
        mine["position"] = np.arange(1, len(mine) + 1)
        parts.append(mine)
    return pd.concat(parts, ignore_index=True)[list(COLUMNS)]


def assign_all(item_ids: Sequence[str], annotators: Sequence[str], *, seed: int) -> pd.DataFrame:
    """Every annotator labels every item, each in their own shuffled order."""
    ids, names = _check(item_ids, annotators)
    rng = np.random.default_rng(seed)
    rows = [(i, a, "all") for a in names for i in ids]
    return _with_positions(rows, names, rng)


def assign_split(item_ids: Sequence[str], annotators: Sequence[str], *, seed: int,
                 double_fraction: float = 0.2,
                 blocks: Sequence[str] | None = None) -> pd.DataFrame:
    """One primary annotator per item, balanced within blocks, plus a second for a random share."""
    ids, names = _check(item_ids, annotators)
    if not 0.0 <= double_fraction <= 1.0:
        raise ValueError("double_fraction must be in [0, 1]")
    if double_fraction > 0 and len(names) < 2:
        raise ValueError("double labelling needs at least two annotators")
    blocks = ["all"] * len(ids) if blocks is None else [str(b) for b in blocks]
    if len(blocks) != len(ids):
        raise ValueError("blocks must match item_ids")

    rng = np.random.default_rng(seed)
    primary_load: Counter = Counter()
    second_load: Counter = Counter()
    rows: list[tuple[str, str, str]] = []
    for block in sorted(set(blocks)):
        block_ids = [i for i, b in zip(ids, blocks) if b == block]
        shuffled = [block_ids[k] for k in rng.permutation(len(block_ids))]
        # Least-loaded annotators first, so remainders do not always fall on the same person.
        order = sorted(names, key=lambda a: (primary_load[a], names.index(a)))
        primary_of = {}
        for j, item in enumerate(shuffled):
            annotator = order[j % len(order)]
            primary_of[item] = annotator
            primary_load[annotator] += 1
            rows.append((item, annotator, "primary"))
        n_double = math.floor(double_fraction * len(block_ids) + 0.5)
        for item in shuffled[:n_double]:  # the shuffle already made this a random subset
            others = [a for a in names if a != primary_of[item]]
            second = min(others, key=lambda a: (primary_load[a] + second_load[a],
                                                second_load[a], names.index(a)))
            second_load[second] += 1
            rows.append((item, second, "second"))
    return _with_positions(rows, names, rng)
