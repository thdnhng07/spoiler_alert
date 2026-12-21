"""P1 ingest: stream the Goodreads files into Parquet without loading any of them whole.

`sentence_id` is "<review_id>_<sentence_index>", with the index counted in the released file, so
it stays valid whatever later stages filter out. Rows are never dropped here: duplicates and
sentences left empty by markup stripping are kept and counted, and P2 decides.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .markup import check_spans, has_span_markers, strip_markup

SENTENCE_SCHEMA = pa.schema([
    ("sentence_id", pa.string()), ("review_id", pa.string()), ("book_id", pa.string()),
    ("work_id", pa.string()), ("user_id", pa.string()), ("rating", pa.int8()),
    ("timestamp", pa.string()), ("sentence_index", pa.int32()), ("n_sentences", pa.int32()),
    ("rel_position", pa.float32()), ("text", pa.string()), ("n_chars", pa.int32()),
    ("n_words", pa.int32()), ("tag", pa.int8()), ("markup_stripped", pa.bool_()),
    ("text_hash", pa.uint64()),
])
REVIEW_SCHEMA = pa.schema([
    ("review_id", pa.string()), ("book_id", pa.string()), ("work_id", pa.string()),
    ("user_id", pa.string()), ("rating", pa.int8()), ("timestamp", pa.string()),
    ("n_sentences", pa.int32()), ("n_tagged", pa.int32()), ("has_spoiler", pa.bool_()),
    ("text_hash", pa.uint64()),
])
SEGMENTATION_SCHEMA = pa.schema([
    ("review_id", pa.string()), ("aligned", pa.bool_()), ("n_unpaired", pa.int32()),
    ("n_spans", pa.int32()), ("n_start_mid", pa.int32()), ("n_end_mid", pa.int32()),
    ("n_either_mid", pa.int32()), ("n_covered", pa.int32()), ("n_covered_untagged", pa.int32()),
    ("n_tagged_uncovered", pa.int32()),
])


class IngestError(ValueError):
    """The input does not have the structure P1 relies on."""


def read_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one record per line of a .json.gz file. A truncated file raises EOFError."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def text_hash(text: str) -> int:
    """64-bit hash of case- and whitespace-normalised text, for counting duplicates."""
    norm = " ".join(text.lower().split())
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "little")


class ChunkedWriter:
    """Parquet writer that buffers rows, and only renames the file into place on success."""

    def __init__(self, path: str | Path, schema: pa.Schema, chunk_rows: int):
        self.path, self.schema, self.chunk_rows = Path(path), schema, chunk_rows
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.part = self.path.with_name(self.path.name + ".part")
        self.rows: list[dict[str, Any]] = []
        self.n_rows = 0

    def __enter__(self) -> "ChunkedWriter":
        self._writer = pq.ParquetWriter(self.part, self.schema, compression="zstd")
        return self

    def add(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        self.n_rows += 1
        if len(self.rows) >= self.chunk_rows:
            self._flush()

    def _flush(self) -> None:
        if self.rows:
            self._writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows = []

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self._flush()
        self._writer.close()
        if exc_type is None:
            os.replace(self.part, self.path)
        else:
            self.part.unlink(missing_ok=True)


def corpus_book_ids(reviews: Iterable[Mapping[str, Any]]) -> set[str]:
    return {str(r["book_id"]) for r in reviews}


def pick_genre(shelves: Iterable[Mapping[str, Any]], genres: Mapping[str, Sequence[str]]) -> str:
    """Genre with the most shelf votes; ties go to the first listed; "unknown" if none match."""
    votes = {str(s["name"]): int(s["count"] or 0) for s in shelves}
    totals = {g: sum(votes.get(name, 0) for name in names) for g, names in genres.items()}
    best = max(totals, key=totals.__getitem__, default=None)
    return best if best is not None and totals[best] > 0 else "unknown"


def build_editions(books: Iterable[Mapping[str, Any]], book_ids: set[str],
                   genres: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """One row per corpus book_id.

    A book with no metadata or no work_id becomes its own work, "book:<book_id>", so that it
    still belongs to exactly one group when P2 splits. `work_id_missing` marks it.
    """
    rows: dict[str, dict[str, Any]] = {}
    for b in books:
        book_id = str(b["book_id"])
        if book_id not in book_ids:
            continue
        if book_id in rows:
            raise IngestError(f"book_id {book_id} appears twice in the book file")
        work_id = str(b.get("work_id") or "").strip()
        rows[book_id] = {
            "book_id": book_id,
            "work_id": work_id or f"book:{book_id}",
            "work_id_missing": not work_id,
            "in_book_file": True,
            "title": b.get("title") or "",
            "description": b.get("description") or "",
            "series_ids": ";".join(str(s) for s in b.get("series") or []),
            "genre": pick_genre(b.get("popular_shelves") or [], genres),
            "ratings_count": int(b.get("ratings_count") or 0),
        }
    for book_id in book_ids - rows.keys():
        rows[book_id] = {
            "book_id": book_id, "work_id": f"book:{book_id}", "work_id_missing": True,
            "in_book_file": False, "title": "", "description": "", "series_ids": "",
            "genre": "unknown", "ratings_count": 0,
        }
    return pd.DataFrame([rows[k] for k in sorted(rows)])


def build_works(editions: pd.DataFrame) -> pd.DataFrame:
    """One row per work, from its most-rated edition that has a description."""
    ranked = editions.assign(_has=editions["description"].str.strip().ne("")).sort_values(
        ["work_id", "_has", "ratings_count", "book_id"], ascending=[True, False, False, True])
    cols = ["work_id", "title", "description", "genre", "series_ids"]
    return ranked.drop_duplicates("work_id")[cols].reset_index(drop=True)


def write_corpus(reviews: Iterable[Mapping[str, Any]], raw_reviews: Iterable[Mapping[str, Any]],
                 work_ids: Mapping[str, str], *, sentences_path: str | Path,
                 reviews_path: str | Path, segmentation_path: str | Path,
                 chunk_rows: int = 200_000, reorder_window: int = 1000) -> dict[str, int]:
    """Write the sentence, review and segmentation tables in one pass over both review files.

    The two files hold the same reviews in almost the same order (the released raw file has one
    neighbouring pair swapped). Raw records are matched by review_id within `reorder_window`
    records; a review missing from either file, or displaced further, stops the run.
    """
    seen: set[str] = set()
    raw_iter = iter(raw_reviews)
    pending: dict[str, Mapping[str, Any]] = {}
    counts = {"markup_stripped": 0, "empty_after_strip": 0, "raw_out_of_order": 0}

    def raw_for(review_id: str) -> Mapping[str, Any]:
        if review_id in pending:
            counts["raw_out_of_order"] += 1
            return pending.pop(review_id)
        for raw in raw_iter:
            raw_id = str(raw["review_id"])
            if raw_id == review_id:
                return raw
            if raw_id in pending:
                raise IngestError(f"review_id {raw_id} appears twice in the raw file")
            pending[raw_id] = raw
            if len(pending) > reorder_window:
                break
        raise IngestError(f"review {review_id}: not found in the raw file within "
                          f"{reorder_window} records of its position")
    with ChunkedWriter(sentences_path, SENTENCE_SCHEMA, chunk_rows) as sent_out, \
            ChunkedWriter(reviews_path, REVIEW_SCHEMA, chunk_rows) as rev_out, \
            ChunkedWriter(segmentation_path, SEGMENTATION_SCHEMA, chunk_rows) as seg_out:
        for r in reviews:
            review_id, book_id = str(r["review_id"]), str(r["book_id"])
            if review_id in seen:
                raise IngestError(f"review_id {review_id} appears twice")
            seen.add(review_id)
            raw = raw_for(review_id)

            tags = [int(t) for t, _ in r["review_sentences"]]
            originals = [s for _, s in r["review_sentences"]]
            if not set(tags) <= {0, 1}:
                raise IngestError(f"review {review_id}: unexpected tag values {sorted(set(tags))}")
            common = {"review_id": review_id, "book_id": book_id, "work_id": work_ids[book_id],
                      "user_id": str(r["user_id"]), "rating": int(r["rating"]),
                      "timestamp": r["timestamp"]}
            n = len(tags)
            texts = []
            for i, (tag, original) in enumerate(zip(tags, originals)):
                text, changed = strip_markup(original)
                texts.append(text)
                counts["markup_stripped"] += changed
                counts["empty_after_strip"] += changed and not text
                sent_out.add({
                    **common, "sentence_id": f"{review_id}_{i}", "sentence_index": i,
                    "n_sentences": n, "rel_position": i / (n - 1) if n > 1 else 0.0,
                    "text": text, "n_chars": len(text), "n_words": len(text.split()),
                    "tag": tag, "markup_stripped": changed, "text_hash": text_hash(text),
                })
            rev_out.add({**common, "n_sentences": n, "n_tagged": sum(tags),
                         "has_spoiler": bool(r["has_spoiler"]),
                         "text_hash": text_hash(" ".join(texts))})

            if has_span_markers(raw["review_text"]):
                c = check_spans(raw["review_text"], originals)
                covered = set(c.covered)
                tagged = {i for i, t in enumerate(tags) if t}
                seg_out.add({
                    "review_id": review_id, "aligned": c.aligned, "n_unpaired": c.n_unpaired,
                    "n_spans": c.n_spans, "n_start_mid": c.n_start_mid, "n_end_mid": c.n_end_mid,
                    "n_either_mid": c.n_either_mid, "n_covered": len(covered),
                    "n_covered_untagged": len(covered - tagged) if c.aligned else 0,
                    "n_tagged_uncovered": len(tagged - covered) if c.aligned else 0,
                })
        if pending or next(raw_iter, None) is not None:
            raise IngestError("the raw file has reviews that the tagged file lacks")
        counts.update(reviews=rev_out.n_rows, sentences=sent_out.n_rows,
                      reviews_with_markers=seg_out.n_rows)
    return counts
