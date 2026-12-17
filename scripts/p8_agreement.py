"""P8: agreement for one annotation batch, and the list of disagreements to adjudicate.

Usage:
    python scripts/p8_agreement.py --config configs/annotation_pilot1.yaml

Reads audit/annotations/<batch>/*.csv (latest answer per item and annotator), reports Fleiss'
kappa (items labelled by everyone, and items labelled by two) and Cohen's kappa per pair, for
the spoiler label and the spoiler type. Writes the report to results/ and the disagreements
(item IDs and reason only, so the adjudicator does not see who said what) next to the answers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.audit import annotations as ann  # noqa: E402
from spoiler_shield.audit.agreement import agreement_report  # noqa: E402
from spoiler_shield.runinfo import display_path, git_commit, load_config, resolve_path  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    batch = str(cfg["batch"])
    batch_dir = resolve_path(cfg["output_dir"]) / batch

    labels = ann.latest(ann.load_batch(batch_dir))
    if labels.empty:
        raise SystemExit(f"no answers in {display_path(batch_dir)}")
    target = float(cfg.get("agreement", {}).get("kappa_target", 0.6))
    report = {
        "stage": "P8", "batch": batch, "git_commit": git_commit(), "kappa_target": target,
        "n_answers": int(len(labels)), "n_items": int(labels["item_id"].nunique()),
        "spoiler": agreement_report(labels, "spoiler"),
        "spoiler_type": agreement_report(labels, "spoiler_type"),
    }
    gate = report["spoiler"].get("all_annotators", {}).get("fleiss_kappa")
    report["gate_passed"] = None if gate is None else bool(gate >= target)

    out = resolve_path(cfg.get("agreement", {}).get("results",
                                                    f"results/audit/{batch}_agreement.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    dis = ann.disagreements(labels)
    dis.to_csv(batch_dir / "disagreements.csv", index=False)

    print(f"{report['n_items']} items, {report['n_answers']} answers")
    if gate is not None:
        print(f"Fleiss' kappa (spoiler, all annotators): {gate:.3f} "
              f"-> {'passes' if gate >= target else 'below'} the {target} target")
    print(f"{len(dis)} disagreements -> {display_path(batch_dir / 'disagreements.csv')}")
    print(f"report -> {display_path(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
