"""P4 tests on invented data: features, selection, and that test tags are never read."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import yaml

from spoiler_shield.features import baselines as fb
from spoiler_shield.features.linear import Design, fit_and_select

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_structural_features_read_cleaned_text():
    df = pd.DataFrame({"rel_position": [0.0, 0.5], "sentence_index": [0, 1], "n_sentences": [1, 3]})
    texts = fb.clean_texts(["WOW he dies !", "fine."])
    out = fb.structural_features(df, texts)
    assert texts[0] == "WOW he dies!"  # the space left by a cut marker is gone
    assert out.loc[0, ["first", "last", "only"]].tolist() == [1, 1, 1]
    assert out.loc[1, ["first", "last", "only"]].tolist() == [0, 0, 0]
    assert out.loc[0, "exclamations"] == 1 and out.loc[0, "all_caps_words"] == 1


def _chunks(rows, size):
    df = pd.DataFrame(rows, columns=["review_id", "work_id", "text"])
    return [df.iloc[i:i + size] for i in range(0, len(df), size)]


ROWS = [("r1", "A", "harry dies"), ("r1", "A", "so sad"), ("r2", "A", "harry wins"),
        ("r3", "B", "harry is fine"), ("r4", "C", "the end")]


@pytest.mark.parametrize("size", [1, 2, 5])
def test_dfiif_matches_hand_count_whatever_the_chunks(size):
    vocab = fb.dfiif_vocabulary(["harry dies", "so sad", "harry wins", "the end"], min_df=1)
    works = ["A", "B", "C"]
    sample = pd.DataFrame({"work_id": ["A", "B"], "text": ["harry dies", "harry"]})
    needed = fb.needed_pairs(vocab, works, sample["work_id"], sample["text"].tolist())
    counter = fb.DfIifCounter(vocab, works, needed)
    for chunk in _chunks(ROWS, size):
        counter.add(chunk)
    df, iif = counter.finish()
    out = fb.dfiif_features(vocab, df, iif, works, sample["work_id"], sample["text"].tolist())
    v = vocab.vocabulary_
    # harry: in 2 of A's 2 reviews, in works A and B of 3; dies: 1 of 2 reviews, only in A.
    assert iif[v["harry"]] == pytest.approx(np.log(4 / 3))
    assert iif[v["dies"]] == pytest.approx(np.log(4 / 2))
    a = [1.0 * np.log(4 / 3), 0.5 * np.log(4 / 2)]
    assert out.loc[0, "dfiif_max"] == pytest.approx(max(a))
    assert out.loc[0, "dfiif_mean"] == pytest.approx(np.mean(a))
    assert out.loc[1, "dfiif_max"] == pytest.approx(1.0 * np.log(4 / 3))  # B: 1 review, has harry


def _reviews():
    return pd.DataFrame({"review_id": ["a1", "a2", "b1"], "user_id": ["ua", "ua", "ub"],
                         "n_sentences": [10, 10, 40], "n_tagged": [5, 1, 0]})


def test_reviewer_rate_leaves_its_own_review_out_and_unseen_users_get_the_prior():
    rate = fb.ReviewerRate(_reviews())
    q = pd.DataFrame({"user_id": ["ua", "ua", "ua", "zz"], "review_id": ["a1", "a2", "new", "x"]})
    f = rate.features(q)
    prior = np.log(rate.a / rate.b)
    ua = lambda t, n: np.log((t + rate.a) / (n - t + rate.b))
    assert f["user_rate_logit"].tolist() == pytest.approx([ua(1, 10), ua(5, 10), ua(6, 20), prior])
    assert f["user_sentences_log"].tolist() == pytest.approx(np.log1p([10, 10, 20, 0]).tolist())


def test_reviewer_rate_ignores_a_review_id_of_another_user():
    rate = fb.ReviewerRate(_reviews())
    f = rate.features(pd.DataFrame({"user_id": ["ub"], "review_id": ["a1"]}))
    assert f["user_sentences_log"].iloc[0] == pytest.approx(np.log1p(40))


def test_selection_uses_validation_ap():
    rng = np.random.default_rng(0)
    x = sp.csr_matrix(rng.normal(size=(400, 5)))
    y = (x[:, 0].toarray().ravel() + rng.normal(size=400) > 1).astype(int)
    _, grid = fit_and_select(x[:300], y[:300], x[300:], y[300:], [0.001, 1.0])
    assert grid["selected"].sum() == 1
    assert grid.loc[grid["selected"], "validation_ap"].iloc[0] == grid["validation_ap"].max()


def test_design_is_fitted_on_training_rows_only():
    d = Design(tfidf={"min_df": 1}, dense=["n"]).fit(["a b", "b c"], pd.DataFrame({"n": [0.0, 2.0]}))
    assert set(d.vectorizer.vocabulary_) == {"a", "b", "c"}
    x = d.transform(["zzz"], pd.DataFrame({"n": [1.0]}))
    assert x.shape == (1, 4) and x[0, 3] == pytest.approx(0.0)


# ---------------------------------------------------------------- end to end

def _load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


@pytest.fixture
def project(tmp_path):
    rng = np.random.default_rng(1)
    words = ["book", "great", "read", "plot", "slow", "fun", "love", "writing"]
    sentences, reviews = [], []
    works = [{"work_id": f"w{i}", "split": {8: "validation", 9: "test"}.get(i % 10, "train")}
             for i in range(60)]
    for w in works:
        for r in range(8):
            rid, user, n = f"{w['work_id']}r{r}", f"u{rng.integers(15)}", int(rng.integers(3, 9))
            tags = 0
            for k in range(n):
                tag = int(rng.random() < 0.25)
                text = " ".join(rng.choice(words, 4)) + (" then harry dies ." if tag else " .")
                sentences.append({"sentence_id": f"{rid}_{k}", "review_id": rid, "work_id": w["work_id"],
                                  "user_id": user, "sentence_index": k, "n_sentences": n,
                                  "rel_position": k / max(n - 1, 1), "text": text, "tag": tag})
                tags += tag
            reviews.append({"review_id": rid, "work_id": w["work_id"], "user_id": user,
                            "n_sentences": n, "n_tagged": tags, "text_hash": len(reviews)})
    s = pd.DataFrame(sentences)
    split_of = {w["work_id"]: w["split"] for w in works}
    digest = "h" * 64
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/manifest.json").write_text(json.dumps(
        {"split_hash": digest, "config": {"seed": "seed"}}), encoding="utf-8")
    pd.DataFrame(works).to_csv(tmp_path / "splits/works.csv", index=False)
    s.to_parquet(tmp_path / "sentences.parquet", row_group_size=37)
    pd.DataFrame(reviews).astype({"text_hash": "uint64"}).to_parquet(tmp_path / "reviews.parquet")
    s["split"], s["split_hash"] = s["work_id"].map(split_of), digest
    for name in ("train", "validation", "test"):
        s[s["split"] == name].to_parquet(tmp_path / f"{name}.parquet")
    rd = s[s["split"] != "train"].assign(split="train_review_disjoint")
    rd.to_parquet(tmp_path / "train_review_disjoint.parquet")
    cfg = {"inputs": {"split_manifest": str(tmp_path / "splits/manifest.json"),
                      "works": str(tmp_path / "splits/works.csv"),
                      **{n: str(tmp_path / f"{n}.parquet") for n in
                         ("train", "validation", "test", "train_review_disjoint", "sentences", "reviews")}},
           "outputs": {"dfiif": str(tmp_path / "out/dfiif.parquet"),
                       "scores_dir": str(tmp_path / "out/scores"), "stats_dir": str(tmp_path / "out/stats")},
           "tfidf": {"ngram_range": [1, 2], "min_df": 1, "sublinear_tf": True, "lowercase": True},
           "dfiif_min_df": 1, "C_grid": [0.1, 1.0],
           "models": {"LR_struct": {"train": "train", "tfidf": False, "dense": ["structural"]},
                      "TFIDF_LR": {"train": "train", "tfidf": True, "dense": []},
                      "TFIDF_LR_RD": {"train": "train_review_disjoint", "tfidf": True, "dense": []},
                      "TFIDF_LR_DFIIF": {"train": "train", "tfidf": True, "dense": ["dfiif"]},
                      "TFIDF_LR_TAGRATE": {"train": "train", "tfidf": True, "dense": ["tagrate"]}}}
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path, config


def _run(config):
    args = ["--config", str(config)]
    assert _load("p4_dfiif")(args) == 0
    assert _load("p4_baselines")(args) == 0


def test_scripts_score_every_sentence_and_never_read_test_tags(project):
    tmp, config = project
    _run(config)
    evaluation = pd.concat([pd.read_parquet(tmp / f"{s}.parquet") for s in ("validation", "test")])
    first = {}
    for model in ("LR_struct", "TFIDF_LR", "TFIDF_LR_RD", "TFIDF_LR_DFIIF", "TFIDF_LR_TAGRATE"):
        scores = pd.read_parquet(tmp / f"out/scores/{model}.parquet")
        assert sorted(scores["sentence_id"]) == sorted(evaluation["sentence_id"])
        assert set(scores["model"]) == {model} and set(scores["seed"]) == {0}
        assert scores["score"].notna().all()
        first[model] = scores
    summary = pd.read_csv(tmp / "out/stats/validation_summary.csv")
    assert (summary.loc[summary["model"] == "TFIDF_LR", "validation_ap"] > 0.9).all()  # "harry dies"

    test = pd.read_parquet(tmp / "test.parquet")
    test.assign(tag=1 - test["tag"]).to_parquet(tmp / "test.parquet")
    _run(config)
    for model, scores in first.items():
        pd.testing.assert_frame_equal(pd.read_parquet(tmp / f"out/scores/{model}.parquet"), scores)


def test_a_stale_split_is_refused(project):
    tmp, config = project
    df = pd.read_parquet(tmp / "validation.parquet")
    df.assign(split_hash="old").to_parquet(tmp / "validation.parquet")
    with pytest.raises(SystemExit, match="split hash"):
        _load("p4_baselines")(["--config", str(config), "--models", "LR_struct"])


def _embeddings(tmp, cfg_path, shuffle=None):
    """Fake SBERT files: one direction carries the 'harry dies' signal."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    folder = tmp / "out/sbert"
    folder.mkdir(parents=True, exist_ok=True)
    cfg["outputs"]["embeddings_dir"] = str(folder)
    cfg["models"] = {"SBERT_LR": {"train": "train", "tfidf": False, "dense": ["sbert"]}}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rng = np.random.default_rng(2)
    for name in ("train", "validation", "test"):
        df = pd.read_parquet(tmp / f"{name}.parquet")
        v = rng.normal(size=(len(df), 4)).astype(np.float32)
        v[:, 0] += 3 * df["text"].str.contains("dies").to_numpy()
        ids = df[["sentence_id"]].reset_index(drop=True)
        if shuffle == name:
            ids = ids.iloc[::-1]
        ids.to_parquet(folder / f"{name}_ids.parquet")
        np.save(folder / f"{name}.npy", v)


def test_sbert_lr_reads_embeddings_in_sample_order(project):
    tmp, config = project
    _embeddings(tmp, config)
    assert _load("p4_baselines")(["--config", str(config)]) == 0
    scores = pd.read_parquet(tmp / "out/scores/SBERT_LR.parquet")
    assert len(scores) == sum(len(pd.read_parquet(tmp / f"{s}.parquet")) for s in ("validation", "test"))
    summary = pd.read_csv(tmp / "out/stats/validation_summary.csv")
    assert summary["validation_ap"].iloc[0] > 0.9 and summary["features"].iloc[0] == 4

    _embeddings(tmp, config, shuffle="validation")
    with pytest.raises(SystemExit, match="order"):
        _load("p4_baselines")(["--config", str(config)])


def test_embed_pools_real_tokens_only():
    torch = pytest.importorskip("torch")
    from spoiler_shield.features import sbert

    class Tok:
        def __call__(self, texts, **kw):
            n = max(len(t.split()) for t in texts)
            ids = torch.tensor([[len(w) for w in t.split()] + [0] * (n - len(t.split())) for t in texts])
            return {"input_ids": ids, "attention_mask": (ids > 0).long()}

    class Model:
        config = type("C", (), {"hidden_size": 2})

        def __call__(self, input_ids, attention_mask):
            h = torch.stack([input_ids.float(), torch.ones_like(input_ids, dtype=torch.float)], -1)
            h[attention_mask == 0] = 100.0  # padding must not count
            return type("O", (), {"last_hidden_state": h})

    out = sbert.embed(["aaa b", "cc"], Tok(), Model(), batch_size=1)
    expected = np.array([[2.0, 1.0], [2.0, 1.0]]) / np.sqrt(5)
    np.testing.assert_allclose(out, expected, rtol=1e-6)
    out2 = sbert.embed(["aaa b", "cc"], Tok(), Model(), batch_size=2)  # with padding
    np.testing.assert_allclose(out2, expected, rtol=1e-6)
