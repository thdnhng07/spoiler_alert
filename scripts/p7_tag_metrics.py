"""P7: tag-based metrics for every model and seed on the test pool.

Usage:
    python scripts/p7_tag_metrics.py --config configs/p7_metrics.yaml

Reads the sentence table and the long score table named in the config, chooses each model's
thresholds on validation tags, evaluates the test pool with book-bootstrap CIs, and writes CSV
tables plus a manifest (config, input hashes, split hash, git commit) to the output directory.
Nothing here reads audit labels.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.eval import METRICS, Subset, evaluate  # noqa: E402
from spoiler_shield.eval.tag_metrics import InputError  # noqa: E402
from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import read_table, read_tables  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-resamples", type=int, help="override bootstrap.n_resamples")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    sentences_path = resolve_path(cfg["inputs"]["sentences"])
    score_paths = sorted(Path(p) for p in glob.glob(str(resolve_path(cfg["inputs"]["scores"]))))
    if not score_paths:
        raise SystemExit(f"no score files match {cfg['inputs']['scores']!r}")
    print(f"sentences: {display_path(sentences_path)}")
    print(f"scores: {len(score_paths)} file(s)")

    sentences = read_table(sentences_path)
    scores = read_tables(score_paths)
    if cfg.get("models"):
        wanted = [str(m) for m in cfg["models"]]
        missing = sorted(set(wanted) - set(scores["model"]))
        if missing:
            raise SystemExit(f"models named in the config have no scores: {missing}")
        scores = scores[scores["model"].isin(wanted)]

    split_hash = None
    if "split_hash" in sentences.columns:
        hashes = sentences["split_hash"].dropna().unique()
        if len(hashes) != 1:
            raise SystemExit(f"the sentence table carries {len(hashes)} split hashes; expected 1")
        split_hash = str(hashes[0])
        expected = cfg.get("expected_split_hash")
        if expected and expected != split_hash:
            raise SystemExit(f"split hash {split_hash} differs from expected {expected}")

    boot = cfg.get("bootstrap", {})
    subsets = [Subset.from_config(s) for s in cfg.get("subsets") or [{"name": "all"}]]
    try:
        result = evaluate(
            sentences, scores,
            recall_target=float(cfg.get("recall_target", 0.9)),
            subsets=subsets,
            pairs=[tuple(p) for p in cfg.get("pairs") or []],
            n_resamples=args.n_resamples or int(boot.get("n_resamples", 1000)),
            seed=int(boot["seed"]),
            ci_level=float(boot.get("ci_level", 0.95)),
            group_col=str(boot.get("group", "work_id")),
            progress=True,
        )
    except InputError as e:
        raise SystemExit(f"input check failed: {e}")

    out_dir = resolve_path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"counts": result.counts, "thresholds": result.thresholds,
              "metrics_by_seed": result.by_seed, "metrics_by_model": result.by_model,
              "pair_differences": result.pairs}
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    write_manifest(
        out_dir / "manifest.json", config=cfg,
        inputs={"sentences": sentences_path, "scores": score_paths},
        extra={"stage": "P7", "split_hash": split_hash, "metrics": list(METRICS),
               "n_resamples_used": args.n_resamples or int(boot.get("n_resamples", 1000))},
    )
    print(f"wrote {', '.join(tables)} and manifest.json to {display_path(out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
