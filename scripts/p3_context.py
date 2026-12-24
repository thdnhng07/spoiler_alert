"""P3: build the context tables, the annotation view, the evaluation flags and the report.

Usage:
    python scripts/p3_context.py --config configs/p3_context.yaml

Tables holding review text go to the gitignored data/ folder; results/p3/ gets numbers only.
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.data import context as cx  # noqa: E402
from spoiler_shield.data.spacing import SPACING_VERSION  # noqa: E402
from spoiler_shield.data.splits import SPLITS  # noqa: E402
from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import read_table, write_table  # noqa: E402


def load_tokenizers(specs: dict) -> dict:
    from transformers import AutoTokenizer
    return {k: AutoTokenizer.from_pretrained(s["name"], revision=s["revision"])
            for k, s in specs.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    inputs = {k: resolve_path(v) for k, v in cfg["inputs"].items()}
    out = {k: resolve_path(v) for k, v in cfg["outputs"].items()}
    missing = [display_path(p) for p in (*inputs.values(), out["eval_table"]) if not p.exists()]
    if missing:
        raise SystemExit(f"run scripts/p2_splits.py first; missing: {', '.join(missing)}")
    tokenizers = load_tokenizers(cfg["tokenizers"])  # first, so a failure writes nothing

    split_hash = json.loads(inputs["split_manifest"].read_text(encoding="utf-8"))["split_hash"]
    frozen = read_table(inputs["frozen_reviews"]).groupby("sample")["review_id"]
    windows = {s: cx.build_windows(read_table(inputs[s]), s, split_hash, frozen.get_group(s))
               for s in SPLITS}
    evaluation = pd.concat([windows["validation"], windows["test"]], ignore_index=True)
    tables = {f"context_{s}": w[cx.CONTEXT_COLUMNS] for s, w in windows.items()}
    tables["annotation_view"] = evaluation[cx.VIEW_COLUMNS]
    flagged = cx.add_flags(read_table(out["eval_table"]), evaluation)

    truncation, spacing = [], []
    for name, tokenizer in tokenizers.items():
        print(f"measuring {name}")
        for split, w in windows.items():
            report = cx.truncation_report(w, cx.assemble(tokenizer, w))
            truncation.append(report.assign(tokenizer=name, split=split))
            cleaned = w[w["text"] != w["target"]]
            before, after = (tokenizer(cleaned[c].tolist(), add_special_tokens=False)["input_ids"]
                             for c in ("text", "target"))
            seen = cleaned["tag"][[a != b for a, b in zip(before, after)]]
            spacing.append({"tokenizer": name, "split": split, "sentences_cleaned": len(cleaned),
                            "token_changes": len(seen), "token_changes_tagged": int(seen.sum())})
    truncation = pd.concat(truncation, ignore_index=True)
    truncation = truncation[["tokenizer", "split", *truncation.columns[:-2]]]

    for s in SPLITS:
        write_table(tables[f"context_{s}"], out["tables_dir"] / f"context_{s}.parquet")
    write_table(tables["annotation_view"], out["annotation_view"])
    write_table(flagged, out["eval_table"])
    write_table(truncation, out["stats_dir"] / "truncation.csv")
    write_table(pd.DataFrame(spacing), out["stats_dir"] / "spacing_tokens.csv")
    write_table(pd.concat([cx.context_report(w).assign(split=s) for s, w in windows.items()])
                [["split", "measure", "count", "of", "pct"]], out["stats_dir"] / "context.csv")
    hashes = {name: cx.content_hash(t) for name, t in tables.items()}
    write_manifest(out["stats_dir"] / "manifest.json", config=cfg, inputs=inputs, extra={
        "stage": "P3", "split_hash": split_hash, "template_version": cx.TEMPLATE_VERSION,
        "spacing_version": SPACING_VERSION, "max_length": cx.MAX_LENGTH,
        "encoder_limit": cx.ENCODER_LIMIT,
        "libraries": {p: version(p) for p in ("transformers", "tokenizers", "sentencepiece")},
        "rows": {name: len(t) for name, t in tables.items()}, "content_hashes": hashes})

    print(truncation[truncation["by"] == "all"].drop(columns=["by", "group"]).to_string(index=False))
    for name, digest in hashes.items():
        print(f"{name}: {len(tables[name]):,} rows, {digest}")
    print(f"report: {display_path(out['stats_dir'])}")
    lost = truncation.loc[(truncation["tokenizer"] == "distilbert") & (truncation["by"] == "all"),
                          "any_cut_pct"].max()
    if lost > 10:
        print(f"STOP: {lost}% of DistilBERT windows lose text (over 10%). Ask the team before P6.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
