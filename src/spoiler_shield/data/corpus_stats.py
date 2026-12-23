"""P1 corpus statistics, computed from the Parquet tables in bounded memory.

Everything returned is a count or a rate: no review text and no user, review or book IDs, so the
tables can be committed.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LENGTH_BINS = [0, 1, 2, 5, 10, 20, 50, np.inf]
LENGTH_LABELS = ["1", "2", "3-5", "6-10", "11-20", "21-50", "51+"]
N_POSITION_BINS = 10
QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]


def _pct(a: float, b: float) -> float:
    return 100.0 * a / b if b else float("nan")


def compare_expected(observed: Mapping[str, float], expected: Mapping[str, float]) -> pd.DataFrame:
    """Observed against the paper's counts. Percentages are compared at two decimals."""
    rows = []
    for name, want in expected.items():
        got = observed[name]
        shown = round(got, 2) if name.endswith("_pct") else got
        rows.append({"quantity": name, "observed": got, "expected": want,
                     "difference": round(shown - want, 2), "matches": shown == want})
    return pd.DataFrame(rows)


def _quantiles_from_counts(counts: Counter) -> dict[str, float]:
    """Nearest-rank quantiles of a value -> frequency table."""
    values = np.array(sorted(counts))
    cum = np.cumsum([counts[v] for v in values])
    return {f"p{int(q * 100)}": float(values[np.searchsorted(cum, q * cum[-1])]) for q in QUANTILES}


def sentence_stats(path: str | Path) -> dict[str, Any]:
    """One pass over the sentence table, one row group at a time; text is never loaded."""
    cols = ["tag", "rel_position", "n_sentences", "n_words", "n_chars", "markup_stripped", "text_hash"]
    f = pq.ParquetFile(path)
    position = np.zeros((N_POSITION_BINS, 2), dtype=np.int64)
    words = {0: Counter(), 1: Counter()}
    hashes, totals = [], Counter()
    for g in range(f.num_row_groups):
        df = f.read_row_group(g, columns=cols).to_pandas()
        tag = df["tag"].to_numpy()
        totals.update(sentences=len(df), tagged=int(tag.sum()),
                      markup_stripped=int(df["markup_stripped"].sum()),
                      empty_text=int((df["n_chars"] == 0).sum()))
        # A single-sentence review has no meaningful position.
        multi = (df["n_sentences"] > 1).to_numpy()
        bins = np.minimum((df["rel_position"].to_numpy() * N_POSITION_BINS).astype(int),
                          N_POSITION_BINS - 1)
        np.add.at(position, (bins[multi], tag[multi]), 1)
        for t in (0, 1):
            words[t].update(df.loc[tag == t, "n_words"].value_counts().to_dict())
        hashes.append(df["text_hash"].to_numpy())

    by_position = pd.DataFrame({
        "position_from": np.arange(N_POSITION_BINS) / N_POSITION_BINS,
        "position_to": np.arange(1, N_POSITION_BINS + 1) / N_POSITION_BINS,
        "sentences": position.sum(axis=1), "tagged": position[:, 1]})
    by_position["tagged_pct"] = 100 * by_position["tagged"] / by_position["sentences"]

    lengths = pd.DataFrame([
        {"group": name, "mean": sum(v * n for v, n in c.items()) / sum(c.values()),
         **_quantiles_from_counts(c)}
        for name, c in (("untagged", words[0]), ("tagged", words[1]), ("all", words[0] + words[1])) if c])

    n_unique = len(np.unique(np.concatenate(hashes))) if hashes else 0
    return {"totals": dict(totals), "n_unique_text": n_unique, "by_position": by_position,
            "length_words": lengths}


def _rate_distribution(reviews: pd.DataFrame, key: str) -> dict[str, float]:
    g = reviews.groupby(key)[["n_tagged", "n_sentences"]].sum()
    rate = 100 * g["n_tagged"] / g["n_sentences"]
    out = {"group": key, "n_groups": len(g), "share_never_tagged_pct": 100 * (g["n_tagged"] == 0).mean(),
           "mean_rate_pct": rate.mean()}
    out.update({f"p{int(q * 100)}_rate_pct": rate.quantile(q) for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)})
    # How concentrated tagging is: the share of all tags from the heaviest 10% of groups.
    top = g["n_tagged"].nlargest(max(1, int(np.ceil(0.1 * len(g))))).sum()
    out["tags_from_top_decile_pct"] = _pct(top, g["n_tagged"].sum())
    return out


def corpus_tables(sentences_path: str | Path, reviews: pd.DataFrame, editions: pd.DataFrame,
                  works: pd.DataFrame, segmentation: pd.DataFrame,
                  expected: Mapping[str, float]) -> dict[str, pd.DataFrame]:
    """Every P1 results table, keyed by file name."""
    s = sentence_stats(sentences_path)
    t = s["totals"]
    if t["sentences"] != reviews["n_sentences"].sum() or t["tagged"] != reviews["n_tagged"].sum():
        raise ValueError("the sentence and review tables disagree; rerun the ingest")

    observed = {"reviews": len(reviews), "books": reviews["book_id"].nunique(),
                "users": reviews["user_id"].nunique(), "sentences": t["sentences"],
                "tagged_pct": _pct(t["tagged"], t["sentences"])}

    flagged, any_tag = reviews["has_spoiler"], reviews["n_tagged"] > 0
    ok = segmentation[segmentation["aligned"]]
    spans = int(ok["n_spans"].sum())
    facts = {
        "tagged_sentences": t["tagged"],
        "works": reviews["work_id"].nunique(),
        "reviews_with_a_tag_pct": _pct(any_tag.sum(), len(reviews)),
        "reviews_flagged_without_tagged_sentence": int((flagged & ~any_tag).sum()),
        "reviews_tagged_without_flag": int((~flagged & any_tag).sum()),
        "duplicate_sentences": t["sentences"] - s["n_unique_text"],
        "duplicate_sentences_pct": _pct(t["sentences"] - s["n_unique_text"], t["sentences"]),
        "duplicate_reviews": int(reviews["text_hash"].duplicated().sum()),
        "sentences_with_markup_stripped": t["markup_stripped"],
        "sentences_empty_after_strip": t["empty_text"],
        "books_missing_from_book_file": int((~editions["in_book_file"]).sum()),
        "books_without_work_id": int(editions["work_id_missing"].sum()),
        "works_without_description": int(works["description"].str.strip().eq("").sum()),
        "works_with_unknown_genre": int((works["genre"] == "unknown").sum()),
        "works_in_a_series": int(works["series_ids"].ne("").sum()),
        "marker_reviews": len(segmentation),
        "marker_reviews_aligned_pct": _pct(len(ok), len(segmentation)),
        "marker_reviews_unpaired": int((segmentation["n_unpaired"] > 0).sum()),
        "spans_checked": spans,
        "spans_start_mid_sentence_pct": _pct(ok["n_start_mid"].sum(), spans),
        "spans_end_mid_sentence_pct": _pct(ok["n_end_mid"].sum(), spans),
        "spans_either_mid_sentence_pct": _pct(ok["n_either_mid"].sum(), spans),
        "covered_sentences_untagged": int(ok["n_covered_untagged"].sum()),
        "tagged_sentences_outside_spans": int(ok["n_tagged_uncovered"].sum()),
    }

    bins = pd.cut(reviews["n_sentences"], LENGTH_BINS, labels=LENGTH_LABELS)
    by_length = reviews.groupby(bins, observed=False).agg(
        reviews=("n_sentences", "size"), sentences=("n_sentences", "sum"),
        tagged=("n_tagged", "sum")).rename_axis("review_length").reset_index()
    by_length["tagged_pct"] = 100 * by_length["tagged"] / by_length["sentences"].replace(0, np.nan)

    by_genre = works["genre"].value_counts().rename_axis("genre").reset_index(name="works")

    return {
        "corpus_counts": compare_expected(observed, expected),
        "corpus_facts": pd.DataFrame({"quantity": facts.keys(), "value": facts.values()}),
        "tag_rate_by_position": s["by_position"],
        "tag_rate_by_review_length": by_length,
        "tag_rate_by_group": pd.DataFrame(
            [_rate_distribution(reviews, k) for k in ("user_id", "book_id", "work_id")]),
        "sentence_length_words": s["length_words"],
        "works_by_genre": by_genre,
    }
