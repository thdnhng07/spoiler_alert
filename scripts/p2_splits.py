"""P2: freeze the work-grouped split and build its sentence tables.

Usage:
    python scripts/p2_splits.py --config configs/p2_splits.yaml

The first run draws the split, passes it through the leakage gate, and freezes it (IDs only) with
its hash. Later runs never draw again: they verify the frozen files and rebuild the data/ tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.data import splits as sp  # noqa: E402
from spoiler_shield.runinfo import (  # noqa: E402
    display_path, load_config, resolve_path, write_manifest)
from spoiler_shield.tables import read_table, write_table  # noqa: E402

REVIEW_COLUMNS = ["review_id", "work_id", "user_id", "n_sentences", "n_tagged", "text_hash"]
FROZEN_KEYS = ("seed", "block", "sentences", "max_reviews_per_work")


def draw(cfg: dict, reviews: pd.DataFrame, books_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    works = read_table(books_path)[["work_id", "genre", "title"]]
    works["n_reviews"] = works["work_id"].map(reviews["work_id"].value_counts()).fillna(0).astype(int)
    works = sp.assign_works(works, cfg["block"], cfg["seed"])
    works["series_in_train"] = sp.series_in_train(works)
    works = works[["work_id", "split", "genre", "n_reviews", "series_in_train"]]
    samples = sp.draw_samples(reviews, works, cfg["sentences"], int(cfg["max_reviews_per_work"]),
                              cfg["seed"])[["review_id", "work_id", "sample"]]
    return (works.sort_values("work_id", ignore_index=True),
            samples.sort_values(["sample", "review_id"], ignore_index=True))


def load_frozen(cfg: dict, out: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = json.loads(out["manifest"].read_text(encoding="utf-8"))
    if any(cfg[k] != manifest["config"][k] for k in FROZEN_KEYS):
        raise SystemExit("the config differs from the one the split was frozen with")
    works, samples = read_table(out["works"]), read_table(out["reviews"])
    digest = sp.split_hash(works, samples)
    if digest != manifest["split_hash"]:
        raise SystemExit(f"split hash mismatch: the files give {digest}, "
                         f"the manifest says {manifest['split_hash']}")
    print("frozen split found and verified; nothing is drawn again")
    return works, samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    inputs = {k: resolve_path(v) for k, v in cfg["inputs"].items()}
    out = {k: resolve_path(v) for k, v in cfg["outputs"].items()}
    missing = [display_path(p) for p in inputs.values() if not p.exists()]
    if missing:
        raise SystemExit(f"run scripts/p1_ingest.py first; missing: {', '.join(missing)}")
    frozen_files = [out["works"], out["reviews"], out["manifest"]]
    absent = [display_path(p) for p in frozen_files if not p.exists()]
    if absent and len(absent) < len(frozen_files):
        raise SystemExit(f"the frozen split is incomplete; restore from git: {', '.join(absent)}")

    cap = int(cfg["max_reviews_per_work"])
    all_reviews = pd.read_parquet(inputs["reviews"], columns=REVIEW_COLUMNS)
    reviews = sp.drop_duplicate_reviews(all_reviews, cfg["seed"])
    works, samples = draw(cfg, reviews, inputs["books"]) if absent else load_frozen(cfg, out)
    digest = sp.split_hash(works, samples)

    checks = sp.check_leakage(works, samples, all_reviews, cap)
    paths = sp.write_sample_tables(inputs["sentences"], samples, all_reviews, out["tables_dir"],
                                   digest)
    checks.append("every sampled review is complete")
    for name in checks:
        print(f"ok: {name}")

    columns = ["sentence_id", "split", "work_id", "tag", "n_chars", "split_hash"]
    write_table(pd.concat([pd.read_parquet(paths[s], columns=columns)
                           for s in ("validation", "test")], ignore_index=True), out["eval_table"])

    tables = sp.split_tables(works, samples, all_reviews, reviews, cap)
    tables["repeated_sentences"] = sp.repeated_sentences(paths, int(cfg["repeat_min_words"]))
    for name, df in tables.items():
        write_table(df, out["stats_dir"] / f"{name}.csv")
        print(f"\n{name}\n{df.to_string(index=False)}")

    if absent:  # last, so a failed run freezes nothing
        write_table(works, out["works"])
        write_table(samples, out["reviews"])
        write_manifest(out["manifest"], config=cfg, inputs=inputs,
                       extra={"stage": "P2", "split_hash": digest, "leakage_checks": checks})
    print(f"\nsplit hash: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
