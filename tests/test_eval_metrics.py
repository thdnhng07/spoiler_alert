"""P7 metric tests: AP, lift, thresholds, hidden share at a recall target, weights."""
import numpy as np
import pytest

from spoiler_shield.eval.metrics import (
    Ranking,
    ap_lift,
    average_precision,
    hidden_share_at_recall,
    metrics_at_threshold,
    select_threshold_for_recall,
    select_threshold_max_f1,
)


def brute_force_ap(y, s):
    """AP from its definition: sum over distinct thresholds of (recall gain) x precision."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    ap, prev_recall = 0.0, 0.0
    for t in sorted(set(s), reverse=True):
        flagged = s >= t
        tp = (y * flagged).sum()
        recall = tp / y.sum()
        ap += (recall - prev_recall) * tp / flagged.sum()
        prev_recall = recall
    return ap


def test_ap_matches_hand_computed_example():
    # Worked by hand: flagged order 0.8(+), 0.4(-), 0.35(+), 0.1(-) -> 0.5*1 + 0.5*(2/3)
    assert average_precision([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(5 / 6)


def test_ap_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        y[0] = 1
        s = np.round(rng.random(200), 1)  # many ties
        assert average_precision(y, s) == pytest.approx(brute_force_ap(y, s))


def test_ap_matches_sklearn_with_weights():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 2, 300)
        y[0] = 1
        s = np.round(rng.normal(size=300), 1)
        w = rng.integers(0, 4, 300).astype(float)
        w[0] = 1.0
        assert average_precision(y, s, w) == pytest.approx(
            sk.average_precision_score(y, s, sample_weight=w))


def test_integer_weights_equal_duplicated_rows():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 100)
    y[:2] = 1
    s = rng.random(100)
    w = rng.integers(0, 3, 100)
    w[:2] = 1
    assert average_precision(y, s, w) == pytest.approx(
        average_precision(np.repeat(y, w), np.repeat(s, w)))


def test_ap_lift_is_ap_over_tag_rate():
    y = [1, 0, 0, 1, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.1, 0.7, 0.3, 0.2, 0.25, 0.05]
    assert ap_lift(y, s) == pytest.approx(average_precision(y, s) / (2 / 8))


def test_ap_undefined_without_tagged_sentences():
    assert np.isnan(average_precision([0, 0, 0], [0.1, 0.2, 0.3]))
    assert np.isnan(ap_lift([0, 0, 0], [0.1, 0.2, 0.3]))


def test_max_f1_threshold_matches_brute_force():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 150)
    y[0] = 1
    s = np.round(rng.random(150), 2)
    best_t, best_f1 = None, -1.0
    for t in sorted(set(s), reverse=True):  # highest threshold wins ties
        flagged = s >= t
        tp = (y * flagged).sum()
        f1 = 2 * tp / (flagged.sum() + y.sum())
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    assert select_threshold_max_f1(y, s) == best_t


def test_metrics_at_threshold_by_hand():
    y = [1, 0, 1, 0, 0]
    s = [0.9, 0.8, 0.4, 0.3, 0.1]
    m = metrics_at_threshold(y, s, threshold=0.4)  # flags 0.9, 0.8, 0.4: tp=2, flagged=3
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(2 * 2 / (3 + 2))
    assert m["hidden_share_sentences"] == pytest.approx(3 / 5)


def test_threshold_above_every_score_flags_nothing():
    m = metrics_at_threshold([1, 0], [0.4, 0.2], threshold=0.9)
    assert np.isnan(m["precision"]) and m["recall"] == 0.0 and m["f1"] == 0.0
    assert m["hidden_share_sentences"] == 0.0


def test_hidden_share_at_recall_by_hand():
    # Tagged sentences sit at ranks 1, 3, 5 and 10 of 10.
    y = [1, 0, 1, 0, 1, 0, 0, 0, 0, 1]
    s = np.arange(10, 0, -1, dtype=float)
    half = hidden_share_at_recall(y, s, target=0.5)
    assert half["recall"] == pytest.approx(0.5)
    assert half["hidden_share_sentences"] == pytest.approx(3 / 10)
    assert half["threshold"] == 8.0
    ninety = hidden_share_at_recall(y, s, target=0.9)  # needs all four: hide everything
    assert ninety["hidden_share_sentences"] == pytest.approx(1.0)
    lengths = [10, 1, 10, 1, 10, 1, 1, 1, 1, 10]
    text = hidden_share_at_recall(y, s, target=0.5, lengths=lengths)
    assert text["hidden_share_text"] == pytest.approx((10 + 1 + 10) / sum(lengths))


def test_exact_recall_target_is_reached_despite_float_error():
    y = [1] * 9 + [0] + [1]
    s = np.arange(11, 0, -1, dtype=float)
    # 9 of 10 tagged sentences among the top 9: recall exactly 0.9 there.
    assert hidden_share_at_recall(y, s, target=0.9)["hidden_share_sentences"] == pytest.approx(9 / 11)


def test_ties_are_never_split():
    r = hidden_share_at_recall([1, 0, 0, 1], [0.5, 0.5, 0.5, 0.5], target=0.25)
    assert r["hidden_share_sentences"] == 1.0


def test_select_threshold_for_recall():
    y = [1, 0, 1, 0, 1, 0, 0, 0, 0, 1]
    s = np.arange(10, 0, -1, dtype=float)
    assert select_threshold_for_recall(y, s, 0.75) == 6.0  # third tagged sentence at score 6


def test_curve_reuse_matches_direct_computation():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 500)
    y[0] = 1
    s = rng.random(500)
    w = rng.integers(0, 3, 500).astype(float)
    w[0] = 1
    r = Ranking.from_scores(y, s)
    assert r.curve(w).average_precision() == pytest.approx(average_precision(y, s, w))
    assert r.curve().average_precision() == pytest.approx(average_precision(y, s))


@pytest.mark.parametrize("y,s", [([0, 2], [0.1, 0.2]), ([0, 1], [0.1, np.nan]), ([], [])])
def test_bad_inputs_are_rejected(y, s):
    with pytest.raises(ValueError):
        average_precision(y, s)
