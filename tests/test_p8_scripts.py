"""P8 scripts end-to-end on synthetic inputs: prepare a batch, annotate, measure agreement."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from spoiler_shield.audit import annotations as ann

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p8_agreement  # noqa: E402
import p8_prepare_batch  # noqa: E402


def _write_inputs(tmp_path, n=12):
    ids = [f"r{i // 3}_{i % 3}" for i in range(n)]
    pd.DataFrame({"sentence_id": ids, "sample": ["prevalence"] * (n // 2) + ["mined"] * (n - n // 2)}
                 ).to_csv(tmp_path / "sample.csv", index=False)
    pd.DataFrame({"sentence_id": ids, "work_id": ["w1"] * n, "left2": "", "left1": "",
                  "target": [f"Sentence {i}." for i in range(n)], "right1": "", "right2": ""}
                 ).to_json(tmp_path / "view.jsonl", orient="records", lines=True)
    pd.DataFrame({"work_id": ["w1"], "title": ["Book"], "description": ["d"]}
                 ).to_csv(tmp_path / "books.csv", index=False)
    pd.DataFrame({"work_id": ["w1"], "plot_summary": ["s"]}).to_csv(tmp_path / "summ.csv", index=False)


def _config(tmp_path, mode):
    cfg = {"stage": "P8", "batch": "b1", "items": str(tmp_path / "items.jsonl"),
           "assignment": str(tmp_path / "assignment.csv"), "output_dir": str(tmp_path / "answers"),
           "guideline_version": "v0", "annotators": ["hieu", "thanh", "trung"],
           "build": {"sample": str(tmp_path / "sample.csv"), "context_view": str(tmp_path / "view.jsonl"),
                     "books": str(tmp_path / "books.csv"), "summaries": str(tmp_path / "summ.csv"),
                     "manifest": str(tmp_path / "manifest.csv"), "assignment_mode": mode,
                     "double_fraction": 0.5},
           "agreement": {"kappa_target": 0.6, "results": str(tmp_path / "agreement.json")}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def test_prepare_split_batch(tmp_path):
    _write_inputs(tmp_path)
    assert p8_prepare_batch.main(["--config", _config(tmp_path, "split")]) == 0
    assignment = pd.read_csv(tmp_path / "assignment.csv")
    assert set(assignment.columns) == {"item_id", "annotator", "role", "position"}
    assert (assignment["role"] == "primary").sum() == 12
    assert (assignment["role"] == "second").sum() == 6  # 50% of each 6-item sample
    manifest = pd.read_csv(tmp_path / "manifest.csv")
    assert list(manifest.columns) == ["item_id", "sentence_id"]
    items = pd.read_json(tmp_path / "items.jsonl", lines=True)
    assert "sentence_id" not in items.columns and "sample" not in items.columns
    # A second run must not silently replace an assignment annotators may already be using.
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        p8_prepare_batch.main(["--config", _config(tmp_path, "split")])


def test_items_inside_repo_must_go_under_data():
    assert p8_prepare_batch._in_repo_outside_data(ROOT / "audit" / "items.jsonl")
    assert not p8_prepare_batch._in_repo_outside_data(ROOT / "data" / "audit" / "items.jsonl")


def test_pilot_batch_then_agreement(tmp_path):
    _write_inputs(tmp_path)
    cfg = _config(tmp_path, "all")
    assert p8_prepare_batch.main(["--config", cfg]) == 0
    assignment = pd.read_csv(tmp_path / "assignment.csv")
    assert assignment.groupby("annotator").size().eq(12).all()

    batch_dir = tmp_path / "answers" / "b1"
    for who in ("hieu", "thanh", "trung"):
        for k, item in enumerate(sorted(assignment["item_id"].unique())):
            yes = k % 2 == 0 if who != "trung" or k > 1 else k % 2 == 1  # trung differs twice
            ann.append(ann.annotation_file(batch_dir, who), ann.Annotation(
                item_id=item, annotator=who, spoiler=yes, spoiler_type="explicit" if yes else "none",
                confidence=3, flag_unreadable=False, guideline_version="v0"))
    assert p8_agreement.main(["--config", cfg]) == 0
    report = json.loads((tmp_path / "agreement.json").read_text(encoding="utf-8"))
    assert report["spoiler"]["all_annotators"]["n_items"] == 12
    assert report["gate_passed"] in (True, False)
    dis = pd.read_csv(batch_dir / "disagreements.csv")
    assert len(dis) == 2 and list(dis.columns) == ["item_id", "reason"]
