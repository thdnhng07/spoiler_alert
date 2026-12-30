"""P4: DF-IIF features for the train, validation and test sentences.

Usage:
    python scripts/p4_dfiif.py --config configs/p4_baselines.yaml

Streams every review in the P1 table once (text only, never a tag) and writes, per sampled
sentence, the max and mean DF-IIF of its words.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from p4_common import load_sample, paths

from spoiler_shield.features import baselines as fb
from spoiler_shield.runinfo import display_path, load_config, write_manifest
from spoiler_shield.tables import read_table, write_table

SAMPLES = ("train", "validation", "test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    inputs, out = paths(cfg)

    samples = {s: load_sample(inputs, s) for s in SAMPLES}
    vocab = fb.dfiif_vocabulary(samples["train"]["text"].tolist(), int(cfg["dfiif_min_df"]))
    works = sorted(read_table(inputs["works"])["work_id"])
    every = pd.concat(samples.values(), ignore_index=True)
    needed = fb.needed_pairs(vocab, works, every["work_id"], every["text"].tolist())

    counter = fb.DfIifCounter(vocab, works, needed)
    source = pq.ParquetFile(inputs["sentences"])
    for group in tqdm(range(source.num_row_groups), unit="row group"):
        chunk = source.read_row_group(group, columns=["review_id", "work_id", "text"]).to_pandas()
        counter.add(chunk)
    df, iif = counter.finish()

    features = pd.concat([
        fb.dfiif_features(vocab, df, iif, works, s["work_id"], s["text"].tolist())
        .assign(sentence_id=s["sentence_id"].to_numpy())
        for s in samples.values()], ignore_index=True)
    write_table(features[["sentence_id", "dfiif_max", "dfiif_mean"]], out["dfiif"])
    counts = {"vocabulary": len(vocab.vocabulary_), "works": len(works),
              "reviews": int(counter.n_reviews.sum()), "sentences": len(features)}
    write_manifest(out["stats_dir"] / "dfiif_manifest.json", config=cfg,
                   inputs={k: inputs[k] for k in ("split_manifest", "works")},
                   extra={"stage": "P4", "counts": counts})
    print(counts)
    print(f"features: {display_path(out['dfiif'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
