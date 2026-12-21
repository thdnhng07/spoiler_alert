"""P2 tests on invented data: grouping, balance, sampling, freezing and the leakage gate."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from spoiler_shield.data import splits as sp

BLOCK = {"train": 8, "validation": 1, "test": 1}
TARGETS = {"train": 400, "validation": 60, "test": 60, "train_review_disjoint": 80}
CAP = 4


def _corpus(n_works=200):
    works = pd.DataFrame({
        "work_id": [f"w{i}" for i in range(n_works)],
        "genre": [["romance", "horror"][i % 2] for i in range(n_works)],
        "title": [f"T{i} (S{i // 4}, #{i % 4})" if i % 3 else f"T{i}" for i in range(n_works)]})
    rows = []
    for i in range(n_works):
        for j in range(2 + (i * 7) % 11):
            rows.append({"review_id": f"r{i}x{j}", "work_id": f"w{i}", "user_id": f"u{(i + j) % 30}",
                         "n_sentences": 1 + (i + j) % 5, "n_tagged": int((i + j) % 6 == 0),
                         "text_hash": len(rows)})
    reviews = pd.DataFrame(rows).astype({"text_hash": "uint64"})
    works["n_reviews"] = works["work_id"].map(reviews["work_id"].value_counts())
    return works, reviews


@pytest.fixture
def drawn():
    works, reviews = _corpus()
    works = sp.assign_works(works, BLOCK, "seed")
    return works, reviews, sp.draw_samples(reviews, works, TARGETS, CAP, "seed")


def _by_work(works):
    return works.set_index("work_id")["split"].sort_index()


def test_split_sizes_and_balance():
    works, _ = _corpus()
    out = sp.assign_works(works, BLOCK, "seed")
    assert out["split"].value_counts().to_dict() == {"train": 160, "validation": 20, "test": 20}
    assert (out[out["split"] == "test"].groupby("genre").size() == 10).all()
    # Every block of ten neighbours in popularity gives one test work, so the means stay close.
    means = out.groupby("split")["n_reviews"].mean()
    assert abs(means["test"] - means["train"]) < 1


def test_split_ignores_row_order_and_follows_the_seed():
    works, _ = _corpus()
    split = _by_work(sp.assign_works(works, BLOCK, "seed"))
    shuffled = works.sample(frac=1, random_state=1)
    assert split.equals(_by_work(sp.assign_works(shuffled, BLOCK, "seed")))
    assert not split.equals(_by_work(sp.assign_works(works, BLOCK, "other")))


def test_leftover_works_all_get_a_split():
    works, _ = _corpus(23)
    assert sp.assign_works(works, BLOCK, "seed")["split"].isin(sp.SPLITS).all()


def test_no_choice_depends_on_the_tags(drawn):
    works, reviews, samples = drawn
    flipped = reviews.assign(n_tagged=reviews["n_sentences"] - reviews["n_tagged"])
    again = sp.draw_samples(flipped, works, TARGETS, CAP, "seed")
    assert samples["review_id"].equals(again["review_id"])


def test_samples_reach_the_target_within_one_review(drawn):
    _, _, samples = drawn
    totals = samples.groupby("sample")["n_sentences"].sum()
    for name, target in TARGETS.items():
        assert target <= totals[name] < target + 5  # the longest review has 5 sentences
    assert samples.groupby(["sample", "work_id"]).size().max() <= CAP


def test_too_small_a_pool_is_an_error(drawn):
    works, reviews, _ = drawn
    with pytest.raises(ValueError, match="available"):
        sp.draw_samples(reviews, works, {**TARGETS, "test": 10**6}, CAP, "seed")


def test_duplicate_reviews_keep_one_copy_even_across_works():
    _, reviews = _corpus()
    reviews.loc[[0, 50, 300], "text_hash"] = 7_000
    out = sp.drop_duplicate_reviews(reviews, "seed")
    assert len(out) == len(reviews) - 2
    assert (out["text_hash"] == 7_000).sum() == 1
    shuffled = sp.drop_duplicate_reviews(reviews.sample(frac=1, random_state=3), "seed")
    assert set(shuffled["review_id"]) == set(out["review_id"])


def test_gate_passes_a_clean_split(drawn):
    works, reviews, samples = drawn
    assert len(sp.check_leakage(works, samples, reviews, CAP)) == 7


def _leak(name, works, samples, reviews):
    """One deliberate leak, or None for an unknown name."""
    i = samples.index[samples["sample"] == "train"][0]
    j = samples.index[samples["sample"] == "test"][0]
    samples = samples.copy()
    if name == "train review in test":
        samples.loc[i, "sample"] = "test"
    elif name == "work in two splits":
        works = pd.concat([works, works.iloc[:1].assign(split="test")])
    elif name == "review twice":
        samples = pd.concat([samples, samples.loc[[j]]], ignore_index=True)
    elif name == "train work in review-disjoint":
        samples.loc[i, "sample"] = sp.REVIEW_DISJOINT
    elif name == "wrong work":
        samples.loc[j, "work_id"] = samples.loc[i, "work_id"]
    elif name == "same text":
        hashes = reviews.set_index("review_id")["text_hash"]
        hashes[samples.loc[i, "review_id"]] = hashes[samples.loc[j, "review_id"]]
        reviews = reviews.assign(text_hash=hashes.to_numpy())
    return works, samples, reviews


@pytest.mark.parametrize("name, message", [
    ("train review in test", "only from works of that split"),
    ("work in two splits", "exactly one split"),
    ("review twice", "no review is in two samples"),
    ("train work in review-disjoint", "only from validation and test works"),
    ("wrong work", "the work P1 gives it"),
    ("same text", "no review text is in two samples"),
])
def test_gate_catches_each_leak(drawn, name, message):
    works, reviews, samples = drawn
    with pytest.raises(sp.LeakageError, match=message):
        sp.check_leakage(*_leak(name, works, samples, reviews), CAP)


def test_gate_checks_the_cap(drawn):
    works, reviews, samples = drawn
    with pytest.raises(sp.LeakageError, match="more than 1 reviews"):
        sp.check_leakage(works, samples, reviews, 1)


@pytest.mark.parametrize("title, names", [
    ("Death Cloud (Young Sherlock Holmes, #1)", {"young sherlock holmes"}),
    ("X (Memory, Sorrow, and Thorn, #2.5)", {"memory, sorrow, and thorn"}),
    ("X (A #1-3; B, #2)", {"a", "b"}),
    ("X (Illustrated)", set()), ("#1 Fan", set()), ("", set()), (None, set()),
])
def test_series_names_from_titles(title, names):
    assert sp.series_names(title) == names


def test_series_flag():
    works = pd.DataFrame({"work_id": list("abcd"), "split": ["train", "test", "test", "validation"],
                          "title": ["A (One, #1; Two, #3)", "B (two,  #4)", "C (Twofold, #1)", "D"]})
    assert sp.series_in_train(works).tolist() == [False, True, False, False]


def test_hash_ignores_order_and_sees_changes(drawn):
    works, _, samples = drawn
    digest = sp.split_hash(works, samples)
    assert digest == sp.split_hash(works.sample(frac=1, random_state=0),
                                   samples.sample(frac=1, random_state=0))
    changed = works.copy()
    changed.loc[0, "split"] = "train" if works.loc[0, "split"] == "test" else "test"
    assert digest != sp.split_hash(changed, samples)


def _main():
    path = Path(__file__).resolve().parents[1] / "scripts" / "p2_splits.py"
    spec = importlib.util.spec_from_file_location("p2_splits", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


@pytest.fixture
def project(tmp_path):
    works, reviews = _corpus()
    rows = [{"sentence_id": f"{r.review_id}_{k}", "review_id": r.review_id, "work_id": r.work_id,
             "sentence_index": k, "text": f"SECRET {r.review_id} {k}", "n_chars": 10,
             "n_words": 3 + 3 * k, "tag": int(k < r.n_tagged), "text_hash": 10 * r.Index + k}
            for r in reviews.itertuples() for k in range(r.n_sentences)]
    works.drop(columns="n_reviews").to_parquet(tmp_path / "books.parquet")
    reviews.to_parquet(tmp_path / "reviews.parquet")
    pd.DataFrame(rows).to_parquet(tmp_path / "sentences.parquet", row_group_size=100)
    cfg = {"inputs": {n: str(tmp_path / f"{n}.parquet") for n in ("sentences", "reviews", "books")},
           "outputs": {"works": str(tmp_path / "splits/works.csv"),
                       "reviews": str(tmp_path / "splits/reviews.csv"),
                       "manifest": str(tmp_path / "splits/manifest.json"),
                       "tables_dir": str(tmp_path / "tables"),
                       "eval_table": str(tmp_path / "eval/sentences.parquet"),
                       "stats_dir": str(tmp_path / "stats")},
           "seed": "seed", "block": BLOCK, "sentences": TARGETS, "max_reviews_per_work": CAP,
           "repeat_min_words": 8}
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path, config, cfg


def _frozen(tmp):
    return {p.name: p.read_bytes() for p in (tmp / "splits").iterdir()}


def test_script_freezes_then_only_verifies(project):
    tmp, config, cfg = project
    main, args = _main(), ["--config", str(config)]
    assert main(args) == 0
    frozen = _frozen(tmp)
    digest = json.loads(frozen["manifest.json"])["split_hash"]

    table = pd.read_parquet(tmp / "eval/sentences.parquet")
    assert set(table["split"]) == {"validation", "test"} and set(table["split_hash"]) == {digest}
    train_works = set(pd.read_parquet(tmp / "tables/train.parquet")["work_id"])
    assert not train_works & set(table["work_id"])
    for path in [*(tmp / "splits").iterdir(), *(tmp / "stats").iterdir()]:
        assert "SECRET" not in path.read_text(encoding="utf-8")  # no text in committed files

    first = pd.read_parquet(tmp / "tables/test.parquet")
    (tmp / "tables/test.parquet").unlink()
    assert main(args) == 0  # rebuilds the tables, leaves the split alone
    pd.testing.assert_frame_equal(pd.read_parquet(tmp / "tables/test.parquet"), first)
    assert _frozen(tmp) == frozen

    # A changed config, an edited file or a missing file stops the run.
    config.write_text(yaml.safe_dump({**cfg, "seed": "other"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="config differs"):
        main(args)
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    works = tmp / "splits/works.csv"
    works.write_text(works.read_text().replace(",test,", ",train,", 1))
    with pytest.raises(SystemExit, match="hash mismatch"):
        main(args)
    works.unlink()
    with pytest.raises(SystemExit, match="incomplete"):
        main(args)


def test_incomplete_review_freezes_nothing(project):
    tmp, config, _ = project
    df = pd.read_parquet(tmp / "sentences.parquet")
    df[df["sentence_index"] != 1].to_parquet(tmp / "sentences.parquet")
    with pytest.raises(sp.LeakageError, match="incomplete"):
        _main()(["--config", str(config)])
    assert not (tmp / "splits").exists()
    assert not list((tmp / "tables").iterdir())
