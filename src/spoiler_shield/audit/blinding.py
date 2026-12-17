"""P8: what annotators (and the zero-shot LLM) are allowed to see.

The audit is blind: annotators never see the tag, the stratum or the model (CLAUDE.md). The
annotation page and the LLM read items only through `blind_view`, which accepts the columns in
VISIBLE_COLUMNS and nothing else. An unexpected column stops the page instead of being dropped
silently, because it means an upstream file was built wrongly.

Item IDs must be opaque (see audit.items.make_item_id): a review or sentence ID could be looked up
on Goodreads, where the reviewer's spoiler tags are visible.
"""
from __future__ import annotations

import re

import pandas as pd

VISIBLE_COLUMNS = ("item_id", "book_title", "description", "plot_summary",
                   "left2", "left1", "target", "right1", "right2")
TEXT_COLUMNS = VISIBLE_COLUMNS[1:]
REQUIRED_COLUMNS = ("item_id", "target")
ITEM_ID_PATTERN = r"^it_[0-9a-f]{10}$"

# Every column outside VISIBLE_COLUMNS is refused; these hints only make the error say why.
FORBIDDEN_HINTS = {
    "tag": "the reviewer's spoiler tag",
    "has_spoiler": "the review's spoiler flag",
    "label": "a label",
    "stratum": "the sampling stratum",
    "sample": "the sample the sentence came from",
    "model": "a model name",
    "score": "a model score",
    "g_hat": "the tag-likelihood score",
    "rank": "a model rank",
    "inclusion_prob": "an inclusion probability",
    "weight": "a sampling weight",
    "sentence_id": "a corpus ID that could be looked up online",
    "review_id": "a corpus ID that could be looked up online",
    "user_id": "the reviewer's ID",
    "book_id": "a corpus ID",
    "work_id": "a corpus ID",
    "rating": "the reviewer's rating",
}


class BlindingError(ValueError):
    """An item table would show annotators something they must not see."""


def check_blind(items: pd.DataFrame) -> None:
    extra = [c for c in items.columns if c not in VISIBLE_COLUMNS]
    if extra:
        reasons = ", ".join(f"{c} ({FORBIDDEN_HINTS.get(c, 'not on the visible list')})"
                            for c in extra)
        raise BlindingError(f"item table has columns annotators must not see: {reasons}")
    missing = [c for c in REQUIRED_COLUMNS if c not in items.columns]
    if missing:
        raise BlindingError(f"item table lacks required columns {missing}")
    ids = items["item_id"].astype(str)
    opaque = ids.str.fullmatch(ITEM_ID_PATTERN)
    if not opaque.all():
        raise BlindingError(f"{int((~opaque).sum())} item IDs are not opaque (expected 'it_' + "
                            "10 hex characters from audit.items.make_item_id)")
    if ids.duplicated().any():
        raise BlindingError("item table has duplicate item IDs")


def blind_view(items: pd.DataFrame) -> pd.DataFrame:
    """The visible columns only, in a fixed order, with missing text as empty strings."""
    check_blind(items)
    out = items.copy()
    for col in TEXT_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    out[list(TEXT_COLUMNS)] = out[list(TEXT_COLUMNS)].fillna("").astype(str)
    out["item_id"] = out["item_id"].astype(str)
    return out[list(VISIBLE_COLUMNS)].reset_index(drop=True)
