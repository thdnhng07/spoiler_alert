"""P2: work-grouped splits, whole-review samples, their hash, and the leakage gate.

Nothing here uses a tag to choose anything. Tags appear only in the report tables.

Samples:
    train, validation, test   from the works of that split
    train_review_disjoint     other reviews of the validation and test works, for the memorization
                              check: the same evaluation sentences, but a model that has seen their
                              books. It holds tags of evaluation books, so only the TF-IDF
                              memorization baseline may be trained on it.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SPLITS = ("train", "validation", "test")
REVIEW_DISJOINT = "train_review_disjoint"
SAMPLES = (*SPLITS, REVIEW_DISJOINT)


class LeakageError(ValueError):
    """A split or sample breaks a leakage rule."""


def random_order(ids: Iterable[str], label: str) -> np.ndarray:
    """A reproducible random key per ID: sorting by it shuffles the IDs."""
    return np.array([hashlib.sha256(f"{label}/{i}".encode()).hexdigest() for i in ids], dtype="S64")


def drop_duplicate_reviews(reviews: pd.DataFrame, seed: str) -> pd.DataFrame:
    """Keep one random copy of each review text, over the whole corpus (so also across splits).

    Whole reviews only: dropping single sentences would break the P3 context windows.
    """
    dup = reviews["text_hash"].duplicated(keep=False).to_numpy()
    copies = reviews[dup]
    copies = copies.iloc[np.argsort(random_order(copies["review_id"], f"{seed}/duplicates"))]
    dropped = copies.index[copies["text_hash"].duplicated()]
    return reviews.drop(index=dropped)


def assign_works(works: pd.DataFrame, block: Mapping[str, int], seed: str) -> pd.DataFrame:
    """Give each work (work_id, genre, n_reviews) a split, balanced on genre and popularity."""
    if works["work_id"].duplicated().any():
        raise ValueError("works must have one row per work_id")
    if set(block) != set(SPLITS) or min(block.values()) < 1:
        raise ValueError(f"block needs a positive count for each of {SPLITS}")
    works = works.assign(_order=random_order(works["work_id"], f"{seed}/works"))
    works = works.sort_values(["genre", "n_reviews", "_order"], ascending=[True, False, True],
                              ignore_index=True)
    size = sum(block.values())
    # A second key ranks works inside each block; ranks map to splits.
    works["_order"] = random_order(works["work_id"], f"{seed}/blocks")
    works["_block"] = np.arange(len(works)) // size
    rank = works.sort_values(["_block", "_order"]).groupby("_block").cumcount()
    slots = np.array([s for s in SPLITS for _ in range(block[s])])
    works["split"] = slots[rank.reindex(works.index).to_numpy()]
    return works.drop(columns=["_order", "_block"])


def sample_reviews(pool: pd.DataFrame, target: int, cap: int, order: np.ndarray) -> pd.DataFrame:
    """Draw whole reviews in random order, at most `cap` per work, until `target` sentences."""
    pool = pool.iloc[np.argsort(order, kind="stable")]
    pool = pool[pool.groupby("work_id").cumcount() < cap]
    total = pool["n_sentences"].cumsum().to_numpy()
    if not len(total) or total[-1] < target:
        raise ValueError(f"only {total[-1] if len(total) else 0} sentences available, "
                         f"target is {target}")
    return pool.iloc[:int(np.searchsorted(total, target)) + 1]


def draw_samples(reviews: pd.DataFrame, works: pd.DataFrame, targets: Mapping[str, int], cap: int,
                 seed: str) -> pd.DataFrame:
    """All four samples, one row per sampled review with a `sample` column."""
    split = reviews["work_id"].map(works.set_index("work_id")["split"])
    if split.isna().any():
        raise LeakageError("some reviews belong to a work without a split")
    parts = {}
    for name in SPLITS:
        pool = reviews[split == name]
        order = random_order(pool["review_id"], f"{seed}/sample/{name}")
        parts[name] = sample_reviews(pool, targets[name], cap, order).assign(sample=name)
    used = set(parts["validation"]["review_id"]) | set(parts["test"]["review_id"])
    pool = reviews[(split != "train") & ~reviews["review_id"].isin(used)]
    order = random_order(pool["review_id"], f"{seed}/sample/{REVIEW_DISJOINT}")
    parts[REVIEW_DISJOINT] = sample_reviews(pool, targets[REVIEW_DISJOINT], cap, order).assign(
        sample=REVIEW_DISJOINT)
    return pd.concat(parts.values(), ignore_index=True)


def series_names(title: str | None) -> set[str]:
    """Series in a Goodreads title: 'Fire (Graceling Realm, #2; Other, #1)' -> two names.

    The metadata's own series IDs cannot be used: each one belongs to a single work.
    """
    match = re.search(r"\(([^()]*#[^()]*)\)\s*$", title or "")
    if not match:
        return set()
    names = (re.sub(r"[\s,]*#.*$", "", part) for part in match.group(1).split(";"))
    return {" ".join(n.casefold().split()) for n in names} - {""}


def series_in_train(works: pd.DataFrame) -> pd.Series:
    """True for works sharing a series with a training work (always False for training works)."""
    names = works["title"].map(series_names)
    train = set().union(*names[works["split"] == "train"])
    return names.map(lambda n: not n.isdisjoint(train)) & (works["split"] != "train")


def split_hash(works: pd.DataFrame, samples: pd.DataFrame) -> str:
    """SHA-256 of the assignments themselves: row order and line endings do not matter."""
    lines = sorted(f"work\t{w}\t{s}" for w, s in zip(works["work_id"], works["split"]))
    lines += sorted(f"review\t{r}\t{w}\t{s}" for r, w, s in
                    zip(samples["review_id"], samples["work_id"], samples["sample"]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def check_leakage(works: pd.DataFrame, samples: pd.DataFrame, reviews: pd.DataFrame,
                  cap: int) -> list[str]:
    """The leakage gate. Raises LeakageError, or returns the list of checks that passed."""
    of_work = works.drop_duplicates("work_id").set_index("work_id")["split"]
    split = samples["work_id"].map(of_work)
    is_rd = samples["sample"] == REVIEW_DISJOINT
    source = samples[["review_id"]].merge(reviews, on="review_id", how="left")
    checks = {
        "every work has exactly one split":
            not works["work_id"].duplicated().any() and works["split"].isin(SPLITS).all(),
        "every review belongs to the work P1 gives it":
            bool((source["work_id"].to_numpy() == samples["work_id"].to_numpy()).all()),
        "train, validation and test reviews come only from works of that split":
            bool((split[~is_rd] == samples["sample"][~is_rd]).all()),
        "review-disjoint training reviews come only from validation and test works":
            bool(split[is_rd].isin(["validation", "test"]).all()),
        "no review is in two samples": not samples["review_id"].duplicated().any(),
        "no review text is in two samples": not source["text_hash"].duplicated().any(),
        f"no work has more than {cap} reviews in a sample":
            bool((samples.groupby(["sample", "work_id"]).size() <= cap).all()),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise LeakageError("; ".join(f"FAILED: {name}" for name in failed))
    return list(checks)


def write_sample_tables(sentences_path: str | Path, samples: pd.DataFrame, reviews: pd.DataFrame,
                        out_dir: str | Path, digest: str) -> dict[str, Path]:
    """Stream the P1 table once and write each sample's sentences, with `split` and `split_hash`.

    Stops, leaving nothing, unless every sampled review is there with all its sentences.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = {s: pa.array(samples.loc[samples["sample"] == s, "review_id"], pa.string())
           for s in SAMPLES}
    paths = {s: out_dir / f"{s}.parquet" for s in SAMPLES}
    parts = {s: p.with_name(p.name + ".part") for s, p in paths.items()}
    found: dict[str, int] = {}
    source = pq.ParquetFile(sentences_path)
    schema = (source.schema_arrow.remove_metadata()
              .append(pa.field("split", pa.string())).append(pa.field("split_hash", pa.string())))
    writers: dict[str, pq.ParquetWriter] = {}
    try:
        for s in SAMPLES:
            writers[s] = pq.ParquetWriter(parts[s], schema, compression="zstd")
        for group in range(source.num_row_groups):
            table = source.read_row_group(group)
            for s in SAMPLES:
                rows = table.filter(pc.is_in(table["review_id"], value_set=ids[s]))
                if not rows.num_rows:
                    continue
                for item in pc.value_counts(rows["review_id"]).to_pylist():
                    found[item["values"]] = found.get(item["values"], 0) + item["counts"]
                n = rows.num_rows
                rows = (rows.append_column("split", pa.array([s] * n, pa.string()))
                        .append_column("split_hash", pa.array([digest] * n, pa.string())))
                writers[s].write_table(rows.cast(schema))
        expected = reviews.set_index("review_id")["n_sentences"].reindex(samples["review_id"])
        if found != expected.to_dict():
            raise LeakageError("some sampled reviews are missing or incomplete in the P1 table")
        for w in writers.values():
            w.close()
        for s in SAMPLES:
            os.replace(parts[s], paths[s])
    finally:
        for w in writers.values():
            w.close()
        source.close()
        for p in parts.values():
            p.unlink(missing_ok=True)
    return paths


def _rate(part: float, whole: float) -> float:
    return round(100 * part / whole, 4) if whole else float("nan")


def split_tables(works: pd.DataFrame, samples: pd.DataFrame, all_reviews: pd.DataFrame,
                 reviews: pd.DataFrame, cap: int) -> dict[str, pd.DataFrame]:
    """Report tables. `all_reviews` is before, `reviews` after dropping duplicate texts."""
    split = reviews["work_id"].map(works.set_index("work_id")["split"])
    by_split = reviews.groupby(split).agg(
        works=("work_id", "nunique"), reviews=("review_id", "size"),
        sentences=("n_sentences", "sum"), tagged=("n_tagged", "sum")).reindex(SPLITS)
    by_split["tagged_pct"] = [_rate(t, n) for t, n in zip(by_split["tagged"], by_split["sentences"])]

    # `samples` may come from the frozen file, which holds IDs only.
    drawn = samples[["review_id", "sample"]].merge(all_reviews, on="review_id", how="left")
    train_users = set(drawn.loc[drawn["sample"] == "train", "user_id"])
    rd_works = set(drawn.loc[drawn["sample"] == REVIEW_DISJOINT, "work_id"])
    series = works.set_index("work_id")["series_in_train"]
    rows = []
    for name in SAMPLES:
        d = drawn[drawn["sample"] == name]
        n = d["n_sentences"].sum()
        per_work = d.groupby("work_id").size()

        def share(mask: pd.Series) -> float:
            return _rate(d.loc[mask, "n_sentences"].sum(), n)

        rows.append({
            "sample": name, "works": len(per_work), "reviews": len(d), "sentences": n,
            "tagged": d["n_tagged"].sum(), "tagged_pct": _rate(d["n_tagged"].sum(), n),
            "users": d["user_id"].nunique(),
            "sentences_by_train_users_pct": share(d["user_id"].isin(train_users)),
            "sentences_series_in_train_pct": share(d["work_id"].map(series)),
            "sentences_work_in_review_disjoint_pct": share(d["work_id"].isin(rd_works)),
            "works_at_cap": int((per_work == cap).sum()),
        })

    popularity = pd.qcut(works["n_reviews"].rank(method="first"), 4,
                         labels=["q1_least_reviewed", "q2", "q3", "q4_most_reviewed"])
    balance = pd.concat([
        pd.crosstab(key.to_numpy(), works["split"].to_numpy()).rename_axis("group").reset_index()
        .assign(variable=variable)
        for variable, key in (("genre", works["genre"]), ("popularity", popularity.astype(str)))],
        ignore_index=True)
    total = balance[list(SPLITS)].sum(axis=1)
    for s in SPLITS:
        balance[f"{s}_pct"] = (100 * balance[s] / total).round(2)
    return {
        "splits": by_split.rename_axis("split").reset_index(),
        "samples": pd.DataFrame(rows),
        "balance": balance[["variable", "group", *SPLITS, *(f"{s}_pct" for s in SPLITS)]],
        "duplicates": pd.DataFrame([{
            "reviews_before": len(all_reviews), "reviews_dropped": len(all_reviews) - len(reviews),
            "sentences_dropped": all_reviews["n_sentences"].sum() - reviews["n_sentences"].sum()}]),
    }


def repeated_sentences(paths: Mapping[str, Path], min_words: int) -> pd.DataFrame:
    """Share of each evaluation sample's sentences whose exact text is also in a training sample."""
    data = {s: pd.read_parquet(p, columns=["text_hash", "n_words"]) for s, p in paths.items()}
    rows = []
    for train in ("train", REVIEW_DISJOINT):
        seen = set(data[train]["text_hash"])
        for name in ("validation", "test"):
            d = data[name]
            hit, long = d["text_hash"].isin(seen), d["n_words"] >= min_words
            rows.append({"train_sample": train, "sample": name,
                         "repeated_pct": _rate(hit.sum(), len(d)),
                         f"repeated_{min_words}plus_words": int((hit & long).sum()),
                         f"repeated_{min_words}plus_words_pct": _rate((hit & long).sum(), long.sum())})
    return pd.DataFrame(rows)
