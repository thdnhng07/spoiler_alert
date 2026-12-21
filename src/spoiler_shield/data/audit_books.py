"""P2: match plot summaries to works by title and author, and choose the audit books."""
from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import pandas as pd

_BOOK_ID = re.compile(r'"book_id": "([^"]+)"')
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def _plain(text: str) -> str:
    """Lower-case letters and digits, without accents or punctuation."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = re.sub(r"['\u2019]", "", text).replace("&", " and ")
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def title_key(title: str | None) -> str:
    """Title without its series note or leading article: 'The Fire (X, #2)' -> 'fire'.

    Subtitles stay: 'A Game of Thrones: The Graphic Novel' is not 'A Game of Thrones'.
    """
    title = re.sub(r"\s*\([^()]*#[^()]*\)\s*$", "", title or "")
    return re.sub(r"^(the|a|an) ", "", _plain(title))


def author_keys(names: str | None) -> set[tuple[str, str]]:
    """(last name, first initial) of each author in a string such as 'A. Smith, Bo Lee and C. Ray'."""
    keys = set()
    for name in re.split(r",|;|&|\band\b", names or ""):
        words = [w for w in _plain(name).split() if w not in _SUFFIXES]
        if words:
            keys.add((words[-1], words[0][0]))
    return keys


def edition_authors(path: str | Path, book_ids: Iterable[str]) -> pd.DataFrame:
    """book_id and author_id of the main authors (no role) of the given editions, streamed."""
    wanted, rows = set(book_ids), []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            match = _BOOK_ID.search(line)  # parsing only the needed lines is much faster
            if match and match.group(1) in wanted:
                book = json.loads(line)
                rows += [(book["book_id"], a["author_id"]) for a in book["authors"] if not a["role"]]
    return pd.DataFrame(rows, columns=["book_id", "author_id"])


def author_names(path: str | Path, author_ids: Iterable[str]) -> dict[str, str]:
    wanted = set(author_ids)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        records = map(json.loads, f)
        return {r["author_id"]: r["name"] for r in records if r["author_id"] in wanted}


def match_summaries(editions: pd.DataFrame, summaries: pd.DataFrame) -> pd.DataFrame:
    """One row (work_id, plot_summary) per work whose title and an author both match one summary.

    `editions` has work_id, title, author (one row per edition and author). Works matching several
    summaries, and summaries matching several works, are left out rather than guessed.
    """
    left = pd.DataFrame({"work_id": editions["work_id"], "title": editions["title"].map(title_key),
                         "keys": editions["author"].map(author_keys)})
    right = pd.DataFrame({"title": summaries["title"].map(title_key),
                          "summary_keys": summaries["author"].map(
                              lambda a: author_keys(a) if isinstance(a, str) else set()),
                          "plot_summary": summaries["summary"].map(html.unescape).str.strip()})
    pairs = left[left["title"] != ""].merge(right.reset_index(names="row"), on="title")
    pairs = pairs[[not a.isdisjoint(b) for a, b in zip(pairs["keys"], pairs["summary_keys"])]]
    pairs = pairs.drop_duplicates(["work_id", "row"])
    unique = ~pairs["work_id"].duplicated(keep=False) & ~pairs["row"].duplicated(keep=False)
    return pairs.loc[unique, ["work_id", "plot_summary"]].sort_values("work_id", ignore_index=True)


def choose_audit_books(matched: pd.DataFrame, works: pd.DataFrame, test_work_ids: pd.Series,
                       described: set[str], min_sentences: int, min_summary_words: int) -> pd.DataFrame:
    """Every eligible test work. `test_work_ids` has one entry per test-pool sentence."""
    out = matched.merge(works[works["split"] == "test"][["work_id", "genre"]], on="work_id")
    out["n_sentences"] = out["work_id"].map(test_work_ids.value_counts()).fillna(0).astype(int)
    out["summary_words"] = out["plot_summary"].str.split().str.len()
    out = out[(out["n_sentences"] >= min_sentences) & (out["summary_words"] >= min_summary_words)
              & out["work_id"].isin(described)]
    return out[["work_id", "genre", "n_sentences", "summary_words"]].reset_index(drop=True)


def list_hash(work_ids: Iterable[str]) -> str:
    """SHA-256 of the sorted work IDs; order and line endings do not matter."""
    return hashlib.sha256("\n".join(sorted(work_ids)).encode()).hexdigest()
