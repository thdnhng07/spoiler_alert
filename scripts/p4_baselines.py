"""P4: fit the linear baselines, choose C on validation tags, and write validation and test scores.

Usage:
    python scripts/p4_baselines.py --config configs/p4_baselines.yaml

Test tags are dropped on loading and never read. Test metrics are P7's job.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from p4_common import load_sample, paths

from spoiler_shield.data.splits import drop_duplicate_reviews
from spoiler_shield.features import baselines as fb
from spoiler_shield.features.linear import Design, fit_and_select, score_table
from spoiler_shield.runinfo import display_path, load_config, write_manifest
from spoiler_shield.tables import read_table, write_table

DENSE = {"structural": fb.STRUCTURAL, "dfiif": ["dfiif_max", "dfiif_mean"],
         "tagrate": ["user_rate_logit", "user_sentences_log"]}


def embeddings(out: dict, name: str, df: pd.DataFrame) -> pd.DataFrame:
    """The sample's SBERT vectors as columns sbert_0, sbert_1, ..., aligned with df."""
    folder = out["embeddings_dir"]
    if not (folder / f"{name}.npy").exists():
        raise SystemExit(f"run scripts/p4_embed.py first; no embeddings for {name}")
    ids = read_table(folder / f"{name}_ids.parquet")["sentence_id"]
    if not ids.equals(df["sentence_id"]):
        raise SystemExit(f"{name}: the embeddings are not in the sample's order; rerun p4_embed.py")
    vectors = np.load(folder / f"{name}.npy")
    return pd.DataFrame(vectors, index=df.index, columns=[f"sbert_{i}" for i in range(vectors.shape[1])])


def reviewer_rate(inputs: dict, split_manifest: dict) -> fb.ReviewerRate:
    """From every review of a training work, with duplicate texts dropped as in P2."""
    works = read_table(inputs["works"])
    train_works = set(works.loc[works["split"] == "train", "work_id"])
    reviews = pd.read_parquet(inputs["reviews"], columns=[
        "review_id", "work_id", "user_id", "n_sentences", "n_tagged", "text_hash"])
    reviews = drop_duplicate_reviews(reviews, split_manifest["config"]["seed"])
    return fb.ReviewerRate(reviews[reviews["work_id"].isin(train_works)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="*", help="only these model IDs (default: all)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    inputs, out = paths(cfg)
    split_manifest = json.loads(inputs["split_manifest"].read_text(encoding="utf-8"))
    specs = {k: v for k, v in cfg["models"].items() if not args.models or k in args.models}

    needed = {"validation", "test", *(s["train"] for s in specs.values())}
    data = {name: load_sample(inputs, name) for name in sorted(needed)}
    blocks = {b for s in specs.values() for b in s["dense"]}
    rate = None
    if "dfiif" in blocks:
        if not out["dfiif"].exists():
            raise SystemExit("run scripts/p4_dfiif.py first")
        dfiif = read_table(out["dfiif"]).set_index("sentence_id")
    if "tagrate" in blocks:
        rate = reviewer_rate(inputs, split_manifest)
    for name, df in data.items():
        extra = [fb.structural_features(df, df["text"].tolist())] if "structural" in blocks else []
        if "dfiif" in blocks and name != "train_review_disjoint":
            extra.append(dfiif.reindex(df["sentence_id"]).set_axis(df.index))
        if rate is not None:
            extra.append(rate.features(df))
        if "sbert" in blocks and name != "train_review_disjoint":
            extra.append(embeddings(out, name, df))
        data[name] = pd.concat([df, *extra], axis=1)
        if "dfiif" in blocks and data[name].get("dfiif_max", pd.Series(0)).isna().any():
            raise SystemExit(f"{name}: some sentences have no DF-IIF; rerun p4_dfiif.py")

    summary, grids = [], []
    for model_id, spec in specs.items():
        train = data[spec["train"]]
        columns = {**DENSE, "sbert": [c for c in train.columns if c.startswith("sbert_")]}
        design = Design(tfidf=cfg["tfidf"] if spec["tfidf"] else None,
                        dense=[c for b in spec["dense"] for c in columns[b]])
        design.fit(train["text"].tolist(), train)
        x = {k: design.transform(data[k]["text"].tolist(), data[k]) for k in (spec["train"], "validation", "test")}
        model, grid = fit_and_select(x[spec["train"]], train["tag"].to_numpy(), x["validation"],
                                     data["validation"]["tag"].to_numpy(), cfg["C_grid"])
        scores = score_table(model, model_id, {s: (data[s]["sentence_id"], x[s]) for s in ("validation", "test")})
        write_table(scores, out["scores_dir"] / f"{model_id}.parquet")
        best = grid[grid["selected"]].iloc[0]
        grids.append(grid.assign(model=model_id))
        summary.append({"model": model_id, "train_sample": spec["train"], "train_sentences": len(train),
                        "features": design.n_features, "C": best["C"],
                        "validation_ap": round(best["validation_ap"], 5),
                        "validation_tag_rate": round(data["validation"]["tag"].mean(), 5)})
        print(f"{model_id}: C={best['C']}, validation AP {best['validation_ap']:.4f}")

    out["stats_dir"].mkdir(parents=True, exist_ok=True)
    tag = "" if not args.models else "_" + "_".join(sorted(specs))
    write_table(pd.DataFrame(summary), out["stats_dir"] / f"validation_summary{tag}.csv")
    write_table(pd.concat(grids)[["model", "C", "validation_ap", "selected"]],
                out["stats_dir"] / f"validation_grid{tag}.csv")
    extra = {"stage": "P4", "split_hash": split_manifest["split_hash"], "models": list(specs)}
    if rate is not None:
        extra["reviewer_rate"] = {
            "prior_a": rate.a, "prior_b": rate.b, "prior_mean": rate.prior_mean,
            "training_users": len(rate.users),
            **{f"{s}_sentences_by_seen_users_pct": round(100 * data[s]["user_id"].isin(rate.users.index).mean(), 4)
               for s in ("validation", "test")}}
    write_manifest(out["stats_dir"] / f"manifest{tag}.json", config=cfg,
                   inputs={k: inputs[k] for k in sorted(needed)}, extra=extra)
    print(f"scores: {display_path(out['scores_dir'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
