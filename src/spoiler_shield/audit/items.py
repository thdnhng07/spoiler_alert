"""P8: build annotation items from sampled sentence IDs.

Joins the sampled sentence IDs with the ±2 annotation view (P3, Thanh) and the book text
(descriptions from P1, Trung; plot summaries from the CMU Book Summary Dataset or Wikipedia).
Returns two tables:

  items     what the annotation page shows. It holds review text: write it under data/
            (gitignored), never under audit/.
  manifest  item_id -> sentence_id, IDs only: commit it under audit/.

A sentence drawn by two samples becomes one item and is labelled once; the sampling frame keeps
each sample's inclusion probability. Items are sorted by their hash ID, an order unrelated to
sample or stratum. Input formats are the proposals in docs/interfaces.md.
"""
from __future__ import annotations

import hashlib
from typing import Iterable

import pandas as pd

from .blinding import check_blind

CONTEXT_COLUMNS = ("sentence_id", "work_id", "left2", "left1", "target", "right1", "right2")
BOOK_COLUMNS = ("work_id", "title", "description")
SUMMARY_COLUMNS = ("work_id", "plot_summary")


def make_item_id(sentence_id: str, salt: str) -> str:
    """Opaque, reproducible item ID: 'it_' + 10 hex characters of SHA-256(salt|sentence_id)."""
    return "it_" + hashlib.sha256(f"{salt}|{sentence_id}".encode("utf-8")).hexdigest()[:10]


def _require(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} lacks columns {missing} (see docs/interfaces.md)")


def build_items(sentence_ids: Iterable[str], context_view: pd.DataFrame, books: pd.DataFrame,
                summaries: pd.DataFrame | None = None, *, salt: str,
                require_summary: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (items, manifest) for the given sentence IDs; duplicates collapse to one item."""
    _require(context_view, CONTEXT_COLUMNS, "context view")
    _require(books, BOOK_COLUMNS, "book table")
    ids = pd.Series(list(sentence_ids), dtype=str).drop_duplicates().reset_index(drop=True)
    if ids.empty:
        raise ValueError("no sentence IDs given")

    ctx = context_view.astype({"sentence_id": str, "work_id": str})
    if ctx["sentence_id"].duplicated().any():
        raise ValueError("context view has duplicate sentence IDs")
    unknown = ids[~ids.isin(ctx["sentence_id"])]
    if not unknown.empty:
        raise ValueError(f"{len(unknown)} sampled sentences are missing from the context view, "
                         f"e.g. {unknown.head(3).tolist()}")
    rows = ids.to_frame("sentence_id").merge(ctx[list(CONTEXT_COLUMNS)], on="sentence_id",
                                             how="left", validate="one_to_one")

    book_text = books[list(BOOK_COLUMNS)].astype({"work_id": str})
    if book_text["work_id"].duplicated().any():
        raise ValueError("book table has duplicate work IDs")
    rows = rows.merge(book_text, on="work_id", how="left", validate="many_to_one")
    if rows["title"].isna().any():
        missing = rows.loc[rows["title"].isna(), "work_id"].unique()
        raise ValueError(f"{len(missing)} works have no book metadata, e.g. {missing[:3].tolist()}")

    if summaries is not None:
        _require(summaries, SUMMARY_COLUMNS, "summary table")
        summ = summaries[list(SUMMARY_COLUMNS)].astype({"work_id": str})
        if summ["work_id"].duplicated().any():
            raise ValueError("summary table has duplicate work IDs")
        rows = rows.merge(summ, on="work_id", how="left", validate="many_to_one")
    else:
        rows["plot_summary"] = pd.NA
    no_summary = rows["plot_summary"].isna() | (rows["plot_summary"].astype(str).str.strip() == "")
    if require_summary and no_summary.any():
        missing = rows.loc[no_summary, "work_id"].unique()
        raise ValueError(f"{len(missing)} works have no plot summary, e.g. {missing[:3].tolist()}; "
                         "audit books are chosen to have one (P2)")

    rows["item_id"] = [make_item_id(s, salt) for s in rows["sentence_id"]]
    if rows["item_id"].duplicated().any():
        raise ValueError("item ID collision; choose another salt")
    rows = rows.sort_values("item_id").reset_index(drop=True)

    items = pd.DataFrame({
        "item_id": rows["item_id"],
        "book_title": rows["title"],
        "description": rows["description"],
        "plot_summary": rows["plot_summary"],
        "left2": rows["left2"], "left1": rows["left1"], "target": rows["target"],
        "right1": rows["right1"], "right2": rows["right2"],
    })
    text_cols = items.columns[1:]
    items[text_cols] = items[text_cols].astype(object).where(items[text_cols].notna(), "").astype(str)
    check_blind(items)
    manifest = rows[["item_id", "sentence_id"]].copy()
    return items, manifest
