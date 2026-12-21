"""P2: match plot summaries to the evaluation works and freeze the audit-book list.

Usage:
    python scripts/p2_audit_books.py --config configs/p2_audit_books.yaml

The list is drawn without looking at tags. Once it is frozen, a rerun rebuilds the summaries table
and stops if the list would come out differently.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.data import audit_books as ab  # noqa: E402
from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import read_table, write_table  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    inputs = {k: resolve_path(v) for k, v in cfg["inputs"].items()}
    out = {k: resolve_path(v) for k, v in cfg["outputs"].items()}
    missing = [display_path(p) for p in inputs.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing inputs: {', '.join(missing)}")

    split_hash = json.loads(inputs["split_manifest"].read_text(encoding="utf-8"))["split_hash"]
    test = pd.read_parquet(inputs["test"], columns=["work_id", "tag", "split_hash"])
    if set(test["split_hash"]) != {split_hash}:
        raise SystemExit("the test table does not carry the frozen split hash; rerun p2_splits.py")

    works = read_table(inputs["works"])
    evaluation = works.loc[works["split"] != "train", "work_id"]  # pilots need summaries too
    editions = pd.read_parquet(inputs["editions"], columns=["book_id", "work_id", "title"])
    editions = editions[editions["work_id"].isin(evaluation)]
    print("reading author IDs from the book metadata (a few minutes)")
    authors = ab.edition_authors(inputs["book_metadata"], editions["book_id"])
    names = ab.author_names(inputs["authors"], authors["author_id"])
    editions = editions.merge(authors.assign(author=authors["author_id"].map(names)), on="book_id")

    matched = ab.match_summaries(editions, pd.read_parquet(inputs["summaries"]))
    description = pd.read_parquet(inputs["books"], columns=["work_id", "description"])
    described = set(description.loc[description["description"].fillna("").str.strip() != "", "work_id"])
    chosen = ab.choose_audit_books(matched, works, test["work_id"], described,
                                   int(cfg["min_sentences"]), int(cfg["min_summary_words"]))

    pool = test[test["work_id"].isin(chosen["work_id"])]
    untagged = int((pool["tag"] == 0).sum())
    mined = cfg["mined_sample"]
    counts = {"evaluation_works_with_summary": len(matched), "audit_books": len(chosen),
              "sentences": len(pool), "untagged": untagged, "tagged": len(pool) - untagged,
              "mined_pool": int(untagged * mined["top_share"])}
    for name, n in counts.items():
        print(f"{name}: {n:,}")
    if counts["mined_pool"] < mined["size"]:
        raise SystemExit(f"too few untagged sentences for a mined sample of {mined['size']}")

    digest = ab.list_hash(chosen["work_id"])
    write_table(matched.assign(summary_source="cmu"), out["plot_summaries"])
    if out["manifest"].exists():
        frozen = json.loads(out["manifest"].read_text(encoding="utf-8"))
        if digest != frozen["audit_books_hash"] or split_hash != frozen["split_hash"]:
            raise SystemExit("the audit-book list differs from the frozen one; nothing was changed")
        print("matches the frozen list")
    else:
        write_table(chosen, out["audit_books"])
        write_manifest(out["manifest"], config=cfg, inputs=inputs, extra={
            "stage": "P2", "split_hash": split_hash, "audit_books_hash": digest, "counts": counts})
    print(f"audit-book hash: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
