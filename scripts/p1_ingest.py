"""P1: stream the raw Goodreads files into the sentence, review, edition and work tables.

Usage:
    python scripts/p1_ingest.py --config configs/p1_ingest.yaml

Tables holding review text go to the gitignored data/ folder; only the manifest is committed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.data.ingest import (  # noqa: E402
    build_editions, build_works, corpus_book_ids, read_records, write_corpus)
from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import write_table  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    inputs = {k: resolve_path(v) for k, v in cfg["inputs"].items()}
    out = {k: resolve_path(v) for k, v in cfg["outputs"].items()}
    missing = [display_path(p) for p in inputs.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing raw files: {', '.join(missing)}")

    n_reviews = cfg.get("expected", {}).get("reviews")
    print("1/3 finding the corpus books")
    book_ids = corpus_book_ids(tqdm(read_records(inputs["reviews"]), total=n_reviews, unit="review"))

    print("2/3 reading book metadata")
    editions = build_editions(tqdm(read_records(inputs["books"]), unit="book"), book_ids, cfg["genres"])
    write_table(editions, out["editions"])
    write_table(build_works(editions), out["books"])

    print("3/3 writing sentences")
    counts = write_corpus(
        tqdm(read_records(inputs["reviews"]), total=n_reviews, unit="review"),
        read_records(inputs["reviews_raw"]),
        dict(zip(editions["book_id"], editions["work_id"])),
        sentences_path=out["sentences"], reviews_path=out["reviews"],
        segmentation_path=out["segmentation"], chunk_rows=int(cfg["chunk_sentences"]))

    write_manifest(out["manifest"], config=cfg, inputs=inputs, extra={"stage": "P1", "counts": counts})
    for name, n in counts.items():
        print(f"{name}: {n:,}")
    print(f"manifest: {display_path(out['manifest'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
