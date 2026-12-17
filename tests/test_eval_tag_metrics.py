"""P7 engine tests: input checks, leakage rules, thresholds from validation only, bootstrap."""
import numpy as np
import pandas as pd
import pytest

from spoiler_shield.eval import (
    ALL,
    InputError,
    LeakageError,
    Subset,
    average_precision,
    evaluate,
    select_thresholds,
)


def synthetic(n_works=40, per_work=25, models=("A", "B"), seeds=(0, 1), seed=0):
    """Synthetic sentence and score tables; model A is better than model B by construction."""
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_works):
        split = "validation" if w < n_works // 2 else "test"
        for i in range(per_work):
            rows.append({"sentence_id": f"w{w}_s{i}", "split": split, "work_id": f"work{w}",
                         "tag": int(rng.random() < 0.15), "n_chars": int(rng.integers(20, 200)),
                         "position": ["first", "middle", "middle", "last"][i % 4],
                         "tag_run": "untagged"})
    sentences = pd.DataFrame(rows)
    sentences.loc[sentences["tag"] == 1, "tag_run"] = np.where(
        rng.random(int(sentences["tag"].sum())) < 0.5, "start", "inside")
    score_rows = []
    for model, strength in zip(models, (2.0, 0.5, 1.0)):
        for s in seeds:
            noise = np.random.default_rng(1000 * s + len(model) + ord(model[0])).normal(size=len(sentences))
            score = strength * sentences["tag"].to_numpy() + noise
            score_rows.append(pd.DataFrame({"sentence_id": sentences["sentence_id"],
                                            "model": model, "seed": s,
                                            "split": sentences["split"], "score": score}))
    return sentences, pd.concat(score_rows, ignore_index=True)


def test_point_estimates_match_direct_metrics():
    sentences, scores = synthetic()
    res = evaluate(sentences, scores, n_resamples=20, seed=1)
    test = sentences[sentences["split"] == "test"]
    sc = scores[(scores["model"] == "A") & (scores["seed"] == 0) & (scores["split"] == "test")]
    sc = sc.set_index("sentence_id").loc[test["sentence_id"], "score"]
    ap = res.by_seed.query("subset == 'all' and model == 'A' and seed == 0 and metric == 'ap'")
    assert ap["value"].item() == pytest.approx(average_precision(test["tag"], sc))


def test_better_model_wins_and_pair_ci_excludes_zero():
    sentences, scores = synthetic(n_works=60)
    res = evaluate(sentences, scores, n_resamples=200, seed=2, pairs=[("A", "B")])
    diff = res.pairs.query("subset == 'all' and metric == 'ap'")
    assert diff["diff"].item() > 0
    assert diff["ci_low"].item() > 0


def test_ci_brackets_point_estimate():
    sentences, scores = synthetic()
    res = evaluate(sentences, scores, n_resamples=200, seed=3)
    ap = res.by_model.query("metric == 'ap'")
    assert (ap["ci_low"] <= ap["mean"]).all() and (ap["mean"] <= ap["ci_high"]).all()


def test_bootstrap_is_reproducible_with_a_seed():
    sentences, scores = synthetic()
    a = evaluate(sentences, scores, n_resamples=30, seed=7).by_seed
    b = evaluate(sentences, scores, n_resamples=30, seed=7).by_seed
    pd.testing.assert_frame_equal(a, b)


def test_seed_mean_and_sd():
    sentences, scores = synthetic()
    res = evaluate(sentences, scores, n_resamples=10, seed=4)
    per_seed = res.by_seed.query("subset == 'all' and model == 'A' and metric == 'ap'")["value"]
    row = res.by_model.query("subset == 'all' and model == 'A' and metric == 'ap'")
    assert row["mean"].item() == pytest.approx(per_seed.mean())
    assert row["sd"].item() == pytest.approx(per_seed.std(ddof=1))
    assert row["n_seeds"].item() == 2


def test_thresholds_ignore_test_tags():
    """Leakage rule: thresholds are chosen on validation tags only."""
    sentences, scores = synthetic()
    before = select_thresholds(sentences, scores, 0.9)
    flipped = sentences.copy()
    is_test = flipped["split"] == "test"
    flipped.loc[is_test, "tag"] = 1 - flipped.loc[is_test, "tag"]
    after = select_thresholds(flipped, scores, 0.9)
    pd.testing.assert_frame_equal(before, after)


def test_work_in_two_splits_is_rejected():
    sentences, scores = synthetic()
    leaked = sentences.copy()
    leaked.loc[leaked.index[0], "work_id"] = leaked.loc[leaked["split"] == "test", "work_id"].iloc[0]
    with pytest.raises(LeakageError):
        evaluate(leaked, scores, n_resamples=5, seed=0)


def test_incomplete_scores_are_rejected():
    sentences, scores = synthetic()
    with pytest.raises(InputError, match="every model and seed"):
        evaluate(sentences, scores.iloc[1:], n_resamples=5, seed=0)


def test_split_disagreement_is_rejected():
    sentences, scores = synthetic()
    bad = scores.copy()
    first_test = bad.index[bad["split"] == "test"][0]
    bad.loc[first_test, "split"] = "validation"
    with pytest.raises(InputError):
        evaluate(sentences, bad, n_resamples=5, seed=0)


def test_duplicate_sentence_ids_are_rejected():
    sentences, scores = synthetic()
    dup = pd.concat([sentences, sentences.iloc[:1]], ignore_index=True)
    with pytest.raises(InputError, match="duplicate"):
        evaluate(dup, scores, n_resamples=5, seed=0)


def test_subsets_middle_only_and_run_start():
    sentences, scores = synthetic(n_works=60)
    subsets = [ALL, Subset("middle_only", rows={"position": ["middle"]}),
               Subset("run_start", positives={"tag_run": ["start"]})]
    res = evaluate(sentences, scores, n_resamples=10, seed=5, subsets=subsets)
    counts = res.counts.set_index("subset")
    test = sentences[sentences["split"] == "test"]
    assert counts.loc["middle_only", "n_sentences"] == (test["position"] == "middle").sum()
    run_start = (test["tag"] == 0) | (test["tag_run"] == "start")
    assert counts.loc["run_start", "n_sentences"] == run_start.sum()
    assert counts.loc["run_start", "n_tagged"] == ((test["tag"] == 1) & (test["tag_run"] == "start")).sum()
    assert set(res.by_seed["subset"]) == {"all", "middle_only", "run_start"}


def test_subset_needing_a_missing_flag_explains_itself():
    sentences, scores = synthetic()
    with pytest.raises(InputError, match="P3 evaluation flag"):
        evaluate(sentences.drop(columns="position"), scores, n_resamples=5, seed=0,
                 subsets=[Subset("middle_only", rows={"position": ["middle"]})])


def test_unknown_pair_model_is_rejected():
    sentences, scores = synthetic()
    with pytest.raises(InputError, match="no scores for model"):
        evaluate(sentences, scores, n_resamples=5, seed=0, pairs=[("A", "Z")])
