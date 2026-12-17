"""P8: build one annotation batch: the items, the item manifest and the annotator assignment.

Usage:
    python scripts/p8_prepare_batch.py --config configs/annotation_pilot1.yaml

Inputs (formats in docs/interfaces.md), all named in the config's `build` section:
  sample        sentence_id[, sample]: the sentences to label (from the sampling frame)
  context_view  P3 ±2 annotation view; books: P1 descriptions; summaries: plot summaries
Outputs:
  items         annotator-visible text, written under data/ (gitignored)
  manifest      item_id -> sentence_id, IDs only (audit/items/)
  assignment    item_id, annotator, role, position, IDs only (audit/assignments/)
The batch's seeds come from public labels (spoiler_shield.audit.seeds), fixed in the
pre-registration.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.audit.assign import assign_all, assign_split  # noqa: E402
from spoiler_shield.audit.items import build_items  # noqa: E402
from spoiler_shield.audit.seeds import audit_seed  # noqa: E402
from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import read_table, write_table  # noqa: E402


def _in_repo_outside_data(path: Path) -> bool:
    """True when `path` is inside the repo but not under data/ (so git could pick it up)."""
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False  # outside the repo (e.g. Drive): git never sees it
    return rel.parts[:1] != ("data",)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing assignment (never after annotation starts)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    batch, build = str(cfg["batch"]), cfg["build"]

    items_path = resolve_path(cfg["items"])
    manifest_path = resolve_path(build["manifest"])
    assignment_path = resolve_path(cfg["assignment"])
    if _in_repo_outside_data(items_path):
        raise SystemExit("items hold review text: inside the repo they must go under data/ "
                         "(gitignored)")
    if assignment_path.exists() and not args.overwrite:
        raise SystemExit(f"{display_path(assignment_path)} exists; refusing to overwrite it")

    inputs = {name: resolve_path(build[name]) for name in ("sample", "context_view", "books")}
    if build.get("summaries"):
        inputs["summaries"] = resolve_path(build["summaries"])
    sample = read_table(inputs["sample"])
    items, manifest = build_items(
        sample["sentence_id"], read_table(inputs["context_view"]), read_table(inputs["books"]),
        read_table(inputs["summaries"]) if "summaries" in inputs else None,
        salt=f"spoiler-shield/{batch}", require_summary=bool(build.get("require_summary", True)),
    )
    write_table(items, items_path)
    write_table(manifest, manifest_path)

    annotators = [str(a) for a in cfg["annotators"]]
    seed = audit_seed(f"assignment/{batch}")
    if build.get("assignment_mode", "split") == "all":
        assignment = assign_all(manifest["item_id"], annotators, seed=seed)
    else:
        blocks = None
        if "sample" in sample.columns:  # balance each annotator's share within each sample
            first = sample.drop_duplicates("sentence_id").set_index("sentence_id")["sample"]
            blocks = manifest["sentence_id"].map(first).astype(str).tolist()
        assignment = assign_split(manifest["item_id"], annotators, seed=seed,
                                  double_fraction=float(build.get("double_fraction", 0.2)),
                                  blocks=blocks)
    write_table(assignment, assignment_path)
    write_manifest(assignment_path.with_suffix(".manifest.json"), config=cfg, inputs=inputs,
                   extra={"stage": "P8", "batch": batch, "assignment_seed": seed,
                          "n_items": len(items)})
    print(f"{len(items)} items -> {display_path(items_path)} (gitignored)")
    print(f"manifest -> {display_path(manifest_path)}; assignment -> {display_path(assignment_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
