"""P4: Sentence-BERT embeddings of the train, validation and test sentences.

Usage:
    python scripts/p4_embed.py --config configs/p4_baselines.yaml

One sample at a time, so a stopped run resumes where it left off. SBERT_LR (P4) and the
cross-fitted spoiler score (P5) both read these files.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from tqdm.auto import tqdm

from p4_common import load_sample, paths

from spoiler_shield.features import sbert
from spoiler_shield.runinfo import display_path, load_config, write_manifest
from spoiler_shield.tables import write_table

SAMPLES = ("validation", "test", "train")  # smallest first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    inputs, out = paths(cfg)
    spec, folder = cfg["sbert"], out["embeddings_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer, model = sbert.load(spec["name"], spec["revision"])

    for name in SAMPLES:
        target = folder / f"{name}.npy"
        if target.exists():
            print(f"{name}: already embedded, skipped")
            continue
        df = load_sample(inputs, name)
        vectors = sbert.embed(df["text"].tolist(), tokenizer, model, int(spec["batch_size"]),
                              int(spec["max_length"]), progress=lambda b: tqdm(b, desc=name, unit="batch"))
        write_table(df[["sentence_id"]], folder / f"{name}_ids.parquet")
        part = folder / f"{name}.part.npy"
        np.save(part, vectors)
        part.replace(target)  # only a finished sample counts
        print(f"{name}: {vectors.shape[0]:,} x {vectors.shape[1]}")

    write_manifest(out["stats_dir"] / "embed_manifest.json", config=cfg,
                   inputs={k: inputs[k] for k in ("split_manifest", *SAMPLES)},
                   extra={"stage": "P4", "model": spec})
    print(f"embeddings: {display_path(folder)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
