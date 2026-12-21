"""P1: corpus statistics, and the check against the paper's counts.

Usage:
    python scripts/p1_stats.py --config configs/p1_ingest.yaml

Writes one CSV per table (counts and rates only) to outputs.stats_dir. Differences from the
expected counts are reported, not treated as errors: the EDA notebook has to explain them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.data.corpus_stats import corpus_tables  # noqa: E402
from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import read_table, write_table  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out = {k: resolve_path(v) for k, v in cfg["outputs"].items()}
    names = ("sentences", "reviews", "editions", "books", "segmentation")
    missing = [display_path(out[n]) for n in names if not out[n].exists()]
    if missing:
        raise SystemExit(f"run scripts/p1_ingest.py first; missing: {', '.join(missing)}")

    tables = corpus_tables(out["sentences"], *(read_table(out[n]) for n in names[1:]),
                           expected=cfg["expected"])
    for name, df in tables.items():
        write_table(df, out["stats_dir"] / f"{name}.csv")
    write_manifest(out["stats_dir"] / "stats_manifest.json", config=cfg,
                   inputs={n: out[n] for n in names}, extra={"stage": "P1"})

    counts = tables["corpus_counts"]
    print(counts.to_string(index=False))
    if not counts["matches"].all():
        print("Some counts differ from the paper: explain each difference in notebooks/01_eda.ipynb.")
    print(f"tables: {display_path(out['stats_dir'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
