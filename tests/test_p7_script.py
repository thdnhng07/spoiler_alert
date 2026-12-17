"""P7 end-to-end: the script reads a config, writes the tables and a manifest without user paths."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from test_eval_tag_metrics import synthetic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p7_tag_metrics  # noqa: E402


def test_script_end_to_end(tmp_path):
    sentences, scores = synthetic(n_works=30)
    sentences["split_hash"] = "abc123"
    sentences.to_csv(tmp_path / "sentences.csv", index=False)
    for model, g in scores.groupby("model"):
        g.to_csv(tmp_path / f"scores_{model}.csv", index=False)
    cfg = {
        "inputs": {"sentences": str(tmp_path / "sentences.csv"),
                   "scores": str(tmp_path / "scores_*.csv")},
        "expected_split_hash": "abc123",
        "outputs": {"dir": str(tmp_path / "out")},
        "recall_target": 0.9,
        "bootstrap": {"n_resamples": 20, "seed": 1},
        "pairs": [["A", "B"]],
        "subsets": [{"name": "all"}, {"name": "middle_only", "rows": {"position": ["middle"]}}],
    }
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert p7_tag_metrics.main(["--config", str(tmp_path / "cfg.yaml")]) == 0

    out = tmp_path / "out"
    for name in ("counts", "thresholds", "metrics_by_seed", "metrics_by_model", "pair_differences"):
        assert (out / f"{name}.csv").exists()
    by_model = pd.read_csv(out / "metrics_by_model.csv")
    assert set(by_model["model"]) == {"A", "B"}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_hash"] == "abc123"
    assert len(manifest["inputs"]["scores"]) == 2
    # Paths outside the repo are reduced to file names, so no user path reaches git.
    assert manifest["inputs"]["sentences"]["path"] == "sentences.csv"


def test_script_stops_on_wrong_split_hash(tmp_path):
    sentences, scores = synthetic(n_works=10)
    sentences["split_hash"] = "abc123"
    sentences.to_csv(tmp_path / "sentences.csv", index=False)
    scores.to_csv(tmp_path / "scores.csv", index=False)
    cfg = {"inputs": {"sentences": str(tmp_path / "sentences.csv"),
                      "scores": str(tmp_path / "scores.csv")},
           "expected_split_hash": "something-else",
           "outputs": {"dir": str(tmp_path / "out")},
           "bootstrap": {"n_resamples": 5, "seed": 1}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="split hash"):
        p7_tag_metrics.main(["--config", str(tmp_path / "cfg.yaml")])
