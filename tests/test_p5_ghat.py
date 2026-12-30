"""P5 tests on invented data: cross-fitting, the sets, c-hat, and that test tags fit nothing."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from spoiler_shield.treatments import ghat

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_top_untagged_skips_tagged_rows_and_breaks_ties_by_id():
    ids = pd.Series(["d", "c", "b", "a", "e"])
    g = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    tag = np.array([1, 0, 0, 0, 0])
    # 4 untagged; int(0.5 * 4) = 2; the tie at 0.5 goes to the smaller IDs "a" and "b".
    assert ghat.top_untagged(ids, g, tag, 0.5).tolist() == [False, False, True, True, False]


def test_random_control_is_reproducible_and_untagged():
    ids = pd.Series([f"s{i}" for i in range(200)])
    tag = (np.arange(200) % 7 == 0).astype(int)
    a = ghat.random_untagged(ids, tag, 30, "label")
    assert a.sum() == 30 and not (a & (tag == 1)).any()
    assert (a == ghat.random_untagged(ids, tag, 30, "label")).all()
    assert (a != ghat.random_untagged(ids, tag, 30, "other")).any()


def test_flagged_and_provisional_c():
    g = np.array([0.8, 0.4, 0.7, 0.5, 0.6])
    tag = np.array([1, 1, 0, 0, 0])
    assert ghat.provisional_c(g, tag) == pytest.approx(0.6)
    assert ghat.flagged(g, tag).tolist() == [False, False, True, False, False]  # 0.6 is not above


def test_cross_fit_scores_each_row_with_a_model_that_never_saw_its_work():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 15)
    x = rng.normal(size=(len(groups), 3))
    y = (rng.random(len(groups)) < 0.3).astype(int)
    g, fold = ghat.cross_fit(x, y, groups, 1.0, 5)
    assert not np.isnan(g).any() and set(fold) == set(range(5))
    for k in range(5):
        held = fold == k
        assert not set(groups[held]) & set(groups[~held])
        refit = ghat.make_model(1.0).fit(x[~held], y[~held]).predict_proba(x[held])[:, 1]
        np.testing.assert_allclose(g[held], refit)


def _load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


@pytest.fixture
def project(tmp_path):
    rng = np.random.default_rng(3)
    digest = "h" * 64
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/manifest.json").write_text(json.dumps({"split_hash": digest}), encoding="utf-8")
    emb = tmp_path / "sbert"
    emb.mkdir()
    sizes = {"train": 40, "validation": 8, "test": 8}
    for name, n_works in sizes.items():
        rows = [{"sentence_id": f"{name}{w}_{k}", "work_id": f"{name}{w}", "tag": int(rng.random() < 0.2),
                 "split_hash": digest} for w in range(n_works) for k in range(25)]
        df = pd.DataFrame(rows)
        df.to_parquet(tmp_path / f"{name}.parquet")
        v = rng.normal(size=(len(df), 4)).astype(np.float32)
        v[:, 0] += 2 * df["tag"].to_numpy()
        df[["sentence_id"]].to_parquet(emb / f"{name}_ids.parquet")
        np.save(emb / f"{name}.npy", v)
    pd.DataFrame({"work_id": ["test0", "test1", "test2"]}).to_csv(tmp_path / "splits/audit_books.csv", index=False)
    (tmp_path / "embed_manifest.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    cfg = {"inputs": {"split_manifest": str(tmp_path / "splits/manifest.json"),
                      **{n: str(tmp_path / f"{n}.parquet") for n in sizes},
                      "audit_books": str(tmp_path / "splits/audit_books.csv"),
                      "embeddings_dir": str(emb), "embed_manifest": str(tmp_path / "embed_manifest.json")},
           "outputs": {"g_train": str(out / "g_train.parquet"), "g_eval": str(out / "g_eval.parquet"),
                       "sets": str(out / "sets.parquet"), "audit_frame": str(out / "frame.parquet"),
                       "stats_dir": str(out / "stats")},
           "C_grid": [0.1, 1.0], "n_folds": 5, "mined_share": 0.1,
           "random_control_label": "test/rc", "frame_quantiles": [0.5, 0.9]}
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path, config


def test_script_outputs_are_complete_and_ignore_test_tags(project):
    tmp, config = project
    assert _load("p5_ghat")(["--config", str(config)]) == 0
    out = tmp / "out"
    g_train = pd.read_parquet(out / "g_train.parquet")
    train = pd.read_parquet(tmp / "train.parquet")
    assert g_train["sentence_id"].tolist() == train["sentence_id"].tolist()
    assert g_train["g"].between(0, 1).all()
    sets = pd.read_parquet(out / "sets.parquet")
    untagged = set(train.loc[train["tag"] == 0, "sentence_id"])
    assert set(sets["sentence_id"]) <= untagged
    stats = json.loads((out / "stats/summary.json").read_text(encoding="utf-8"))
    assert stats["sets"]["H"] == stats["sets"]["random_control"] == int(0.1 * len(untagged))
    frame = pd.read_parquet(out / "frame.parquet")
    assert set(frame["work_id"]) == {"test0", "test1", "test2"}
    assert frame["mined_pool"].sum() == int(0.1 * (frame["tag"] == 0).sum())
    assert not frame.loc[frame["mined_pool"], "tag"].any()

    # Flip every test tag: every g-hat and every training set must stay the same.
    first = (g_train, pd.read_parquet(out / "g_eval.parquet"), sets)
    test = pd.read_parquet(tmp / "test.parquet")
    test.assign(tag=1 - test["tag"]).to_parquet(tmp / "test.parquet")
    assert _load("p5_ghat")(["--config", str(config)]) == 0
    for before, name in zip(first, ("g_train", "g_eval", "sets")):
        pd.testing.assert_frame_equal(before, pd.read_parquet(out / f"{name}.parquet"))


def test_embeddings_out_of_order_are_refused(project):
    tmp, config = project
    ids = pd.read_parquet(tmp / "sbert/train_ids.parquet")
    ids.iloc[::-1].reset_index(drop=True).to_parquet(tmp / "sbert/train_ids.parquet")
    with pytest.raises(SystemExit, match="order"):
        _load("p5_ghat")(["--config", str(config)])
