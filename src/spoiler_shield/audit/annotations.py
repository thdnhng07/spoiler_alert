"""P8: annotation records: validation, append-only storage, latest label, disagreements, final labels.

One CSV per annotator and batch (audit/annotations/<batch>/<annotator>.csv), so two annotators
never write to the same file. Rows hold IDs and labels only (CLAUDE.md): no free text and no
sentence text. A changed answer is appended as a new row; the latest row per (item, annotator)
is that annotator's label.

Adjudications use the same record, written to <batch>/adjudications.csv by the annotator who
did not label the item (guideline section 8).
"""
from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

SPOILER_TYPES = ("explicit", "subtle", "context-dependent")
NO_TYPE = "none"
CONFIDENCE_LEVELS = (1, 2, 3)
COLUMNS = ("item_id", "annotator", "spoiler", "spoiler_type", "confidence", "flag_unreadable",
           "guideline_version", "saved_utc")
ANNOTATOR_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
ADJUDICATION_FILE = "adjudications.csv"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class Annotation:
    item_id: str
    annotator: str
    spoiler: bool
    spoiler_type: str          # one of SPOILER_TYPES when spoiler, else "none"
    confidence: int            # 1 = a guess, 2 = fairly sure, 3 = certain
    flag_unreadable: bool      # not English, garbled, or not a sentence
    guideline_version: str
    saved_utc: str = field(default_factory=_now)

    def __post_init__(self) -> None:
        if not ANNOTATOR_PATTERN.fullmatch(self.annotator):
            raise ValueError(f"annotator name {self.annotator!r} must be lower-case letters, "
                             "digits, '-' or '_'")
        if not self.item_id:
            raise ValueError("item_id is empty")
        if self.spoiler and self.spoiler_type not in SPOILER_TYPES:
            raise ValueError(f"a spoiler needs a type in {SPOILER_TYPES}")
        if not self.spoiler and self.spoiler_type != NO_TYPE:
            raise ValueError(f"a non-spoiler must have type {NO_TYPE!r}")
        if self.confidence not in CONFIDENCE_LEVELS:
            raise ValueError(f"confidence must be one of {CONFIDENCE_LEVELS}")
        if not self.guideline_version:
            raise ValueError("guideline_version is empty")

    def as_row(self) -> dict:
        row = asdict(self)
        row["spoiler"] = int(self.spoiler)
        row["flag_unreadable"] = int(self.flag_unreadable)
        return row


def annotation_file(batch_dir: str | Path, annotator: str) -> Path:
    if not ANNOTATOR_PATTERN.fullmatch(annotator):
        raise ValueError(f"bad annotator name {annotator!r}")
    return Path(batch_dir) / f"{annotator}.csv"


def append(path: str | Path, annotation: Annotation) -> None:
    """Append one record, writing the header when the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        if new:
            writer.writeheader()
        writer.writerow(annotation.as_row())


def load(paths: Iterable[str | Path]) -> pd.DataFrame:
    """All records from the given files, in file order (missing files are skipped)."""
    frames = []
    for p in paths:
        p = Path(p)
        if p.exists() and p.stat().st_size > 0:
            df = pd.read_csv(p, dtype={"item_id": str, "annotator": str, "spoiler_type": str,
                                       "guideline_version": str, "saved_utc": str})
            missing = [c for c in COLUMNS if c not in df.columns]
            if missing:
                raise ValueError(f"{p}: missing columns {missing}")
            frames.append(df[list(COLUMNS)])
    if not frames:
        return pd.DataFrame(columns=list(COLUMNS))
    out = pd.concat(frames, ignore_index=True)
    out["_order"] = range(len(out))
    return out


def load_batch(batch_dir: str | Path) -> pd.DataFrame:
    """Every annotator file in a batch folder (not the adjudications)."""
    files = sorted(p for p in Path(batch_dir).glob("*.csv")
                   if p.name not in (ADJUDICATION_FILE, "disagreements.csv"))
    return load(files)


def latest(records: pd.DataFrame) -> pd.DataFrame:
    """The latest record per (item, annotator)."""
    if records.empty:
        return records.drop(columns="_order", errors="ignore")
    order = records.sort_values(["saved_utc", "_order"]) if "_order" in records else \
        records.sort_values("saved_utc")
    out = order.drop_duplicates(["item_id", "annotator"], keep="last")
    return out.drop(columns="_order", errors="ignore").reset_index(drop=True)


def disagreements(labels: pd.DataFrame) -> pd.DataFrame:
    """Items labelled by two or more annotators who differ on spoiler, or on the spoiler type.

    Returns IDs and the reason only, so the adjudicator does not see who said what.
    """
    rows = []
    for item, g in labels.groupby("item_id", sort=True):
        if g["annotator"].nunique() < 2:
            continue
        if g["spoiler"].nunique() > 1:
            rows.append({"item_id": item, "reason": "spoiler"})
        elif int(g["spoiler"].iloc[0]) == 1 and g["spoiler_type"].nunique() > 1:
            rows.append({"item_id": item, "reason": "type"})
    return pd.DataFrame(rows, columns=["item_id", "reason"])


def final_labels(labels: pd.DataFrame, adjudications: pd.DataFrame | None = None,
                 *, require_third_party: bool = True) -> pd.DataFrame:
    """One label per item: single, agreed, or adjudicated. Raises if a disagreement is open."""
    open_items = disagreements(labels)
    adj = latest(adjudications) if adjudications is not None and not adjudications.empty else \
        pd.DataFrame(columns=list(COLUMNS))
    adj = adj.drop_duplicates("item_id", keep="last").set_index("item_id")
    unresolved = sorted(set(open_items["item_id"]) - set(adj.index))
    if unresolved:
        raise ValueError(f"{len(unresolved)} disagreements have no adjudication, "
                         f"e.g. {unresolved[:5]}")

    rows = []
    for item, g in labels.groupby("item_id", sort=True):
        if item in set(open_items["item_id"]):
            a = adj.loc[item]
            if require_third_party and a["annotator"] in set(g["annotator"]):
                raise ValueError(f"{item}: adjudicated by {a['annotator']}, who labelled it")
            rows.append({"item_id": item, "spoiler": int(a["spoiler"]),
                         "spoiler_type": a["spoiler_type"], "n_annotators": len(g),
                         "source": "adjudicated"})
        else:
            first = g.iloc[0]
            rows.append({"item_id": item, "spoiler": int(first["spoiler"]),
                         "spoiler_type": first["spoiler_type"], "n_annotators": len(g),
                         "source": "single" if len(g) == 1 else "agreed"})
    return pd.DataFrame(rows, columns=["item_id", "spoiler", "spoiler_type", "n_annotators",
                                       "source"])
