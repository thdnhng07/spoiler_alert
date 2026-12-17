"""P8 tests: seeds, blinding, items, assignment, annotation storage, agreement."""
import numpy as np
import pandas as pd
import pytest

from spoiler_shield.audit import agreement, annotations, assign, blinding, items, mock, seeds

# ---------------------------------------------------------------- seeds

def test_seeds_are_stable_and_documented():
    # These values are written into audit/preregistration.md; they must never drift.
    assert seeds.audit_seed("prevalence_sample") == 954931414
    assert seeds.audit_seed("mined_sample") == 3504051433
    assert seeds.derive_seed("spoiler-shield/p7/bootstrap") == 2076161492
    assert 0 <= seeds.derive_seed("x") < 2**32


# ---------------------------------------------------------------- blinding

@pytest.mark.parametrize("column", ["tag", "stratum", "model", "score", "g_hat", "sample",
                                    "sentence_id", "review_id", "inclusion_prob"])
def test_blind_view_refuses_hidden_columns(column):
    df = mock.mock_items()
    df[column] = 1
    with pytest.raises(blinding.BlindingError, match=column):
        blinding.blind_view(df)


def test_blind_view_refuses_readable_item_ids():
    df = mock.mock_items()
    df.loc[0, "item_id"] = "prevalence_h3_001"  # would leak the stratum
    with pytest.raises(blinding.BlindingError, match="opaque"):
        blinding.blind_view(df)


def test_blind_view_fills_missing_text_and_orders_columns():
    df = mock.mock_items().drop(columns=["right2", "plot_summary"])
    view = blinding.blind_view(df)
    assert tuple(view.columns) == blinding.VISIBLE_COLUMNS
    assert (view["right2"] == "").all()


# ---------------------------------------------------------------- items

def _inputs():
    ctx = pd.DataFrame({
        "sentence_id": ["r1_0", "r1_1", "r2_0"], "work_id": ["w1", "w1", "w2"],
        "left2": ["", "", ""], "left1": ["", "Hello.", None], "target": ["Hello.", "Bye.", "Hi."],
        "right1": ["Bye.", "", ""], "right2": ["", "", ""],
        "tag": [0, 1, 0],  # extra columns in the context view must not reach the items
    })
    books = pd.DataFrame({"work_id": ["w1", "w2"], "title": ["Book 1", "Book 2"],
                          "description": ["d1", "d2"]})
    summaries = pd.DataFrame({"work_id": ["w1", "w2"], "plot_summary": ["s1", "s2"]})
    return ctx, books, summaries


def test_build_items_joins_text_and_keeps_ids_out_of_view():
    ctx, books, summaries = _inputs()
    its, manifest = items.build_items(["r1_1", "r2_0", "r1_1"], ctx, books, summaries, salt="t")
    assert len(its) == 2 and len(manifest) == 2          # the duplicate collapsed
    assert tuple(its.columns) == blinding.VISIBLE_COLUMNS  # no tag, no corpus IDs
    assert list(manifest.columns) == ["item_id", "sentence_id"]
    row = its.set_index("item_id").loc[items.make_item_id("r1_1", "t")]
    assert row["target"] == "Bye." and row["left1"] == "Hello." and row["plot_summary"] == "s1"
    assert its.loc[its["target"] == "Hi.", "left1"].item() == ""  # missing neighbour -> ""


def test_build_items_requires_summaries_for_audit_books():
    ctx, books, _ = _inputs()
    with pytest.raises(ValueError, match="plot summary"):
        items.build_items(["r1_0"], ctx, books, None, salt="t")
    its, _ = items.build_items(["r1_0"], ctx, books, None, salt="t", require_summary=False)
    assert its["plot_summary"].item() == ""


def test_build_items_reports_unknown_sentences():
    ctx, books, summaries = _inputs()
    with pytest.raises(ValueError, match="missing from the context view"):
        items.build_items(["nope"], ctx, books, summaries, salt="t")


# ---------------------------------------------------------------- assignment

def test_assign_all_gives_everyone_every_item_in_different_orders():
    ids = [f"it_{i:010x}" for i in range(60)]
    a = assign.assign_all(ids, ["hieu", "thanh", "trung"], seed=1)
    assert len(a) == 180
    assert a.groupby("annotator")["item_id"].nunique().eq(60).all()
    orders = {name: g.sort_values("position")["item_id"].tolist() for name, g in a.groupby("annotator")}
    assert orders["hieu"] != orders["thanh"]


def test_assign_split_balances_each_block_and_double_labels_a_fifth():
    ids = [f"it_{i:010x}" for i in range(300)]
    blocks = ["prevalence"] * 150 + ["mined"] * 90 + ["pairwise"] * 60
    names = ["hieu", "thanh", "trung"]
    a = assign.assign_split(ids, names, seed=2, double_fraction=0.2, blocks=blocks)
    prim = a[a["role"] == "primary"]
    assert prim["item_id"].is_unique and len(prim) == 300
    block_of = dict(zip(ids, blocks))
    per_block = prim.assign(block=prim["item_id"].map(block_of)).groupby(["block", "annotator"]).size()
    assert per_block.groupby(level="block").agg(lambda s: s.max() - s.min()).max() <= 1
    second = a[a["role"] == "second"]
    assert len(second) == 30 + 18 + 12
    merged = second.merge(prim, on="item_id", suffixes=("_2", "_1"))
    assert (merged["annotator_2"] != merged["annotator_1"]).all()
    totals = a.groupby("annotator").size()
    assert totals.max() - totals.min() <= 1
    for _, g in a.groupby("annotator"):
        assert sorted(g["position"]) == list(range(1, len(g) + 1))


def test_assignment_is_reproducible():
    ids = [f"it_{i:010x}" for i in range(50)]
    a = assign.assign_split(ids, ["a", "b", "c"], seed=3)
    b = assign.assign_split(ids, ["a", "b", "c"], seed=3)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- annotations

def _ann(item, who, spoiler, kind="none", conf=3, when=None):
    kwargs = {} if when is None else {"saved_utc": when}
    return annotations.Annotation(item_id=item, annotator=who, spoiler=spoiler, spoiler_type=kind,
                                  confidence=conf, flag_unreadable=False,
                                  guideline_version="v0", **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"spoiler": True, "spoiler_type": "none"},
    {"spoiler": False, "spoiler_type": "explicit"},
    {"confidence": 5},
    {"annotator": "Hieu Tran"},
])
def test_annotation_validation(kwargs):
    base = {"item_id": "it_0000000000", "annotator": "hieu", "spoiler": False,
            "spoiler_type": "none", "confidence": 2, "flag_unreadable": False,
            "guideline_version": "v0"}
    with pytest.raises(ValueError):
        annotations.Annotation(**{**base, **kwargs})


def test_append_load_latest_round_trip(tmp_path):
    path = annotations.annotation_file(tmp_path / "pilot1", "hieu")
    annotations.append(path, _ann("it_a", "hieu", False, when="2026-12-17T10:00:00.000000+00:00"))
    annotations.append(path, _ann("it_b", "hieu", True, "subtle", when="2026-12-17T10:01:00.000000+00:00"))
    annotations.append(path, _ann("it_a", "hieu", True, "explicit", when="2026-12-17T10:02:00.000000+00:00"))
    records = annotations.load([path])
    assert len(records) == 3
    assert set(records.columns) - {"_order"} == set(annotations.COLUMNS)  # IDs and labels only
    lat = annotations.latest(records).set_index("item_id")
    assert lat.loc["it_a", "spoiler"] == 1 and lat.loc["it_a", "spoiler_type"] == "explicit"


def test_disagreements_and_adjudication():
    labels = pd.DataFrame([r.as_row() for r in [
        _ann("it_1", "hieu", True, "explicit"), _ann("it_1", "thanh", False),      # spoiler
        _ann("it_2", "hieu", True, "subtle"), _ann("it_2", "trung", True, "explicit"),  # type
        _ann("it_3", "thanh", False), _ann("it_3", "trung", False),               # agreed
        _ann("it_4", "hieu", True, "explicit"),                                   # single
    ]])
    d = annotations.disagreements(labels)
    assert dict(zip(d["item_id"], d["reason"])) == {"it_1": "spoiler", "it_2": "type"}
    with pytest.raises(ValueError, match="no adjudication"):
        annotations.final_labels(labels)
    adj = pd.DataFrame([_ann("it_1", "trung", True, "subtle").as_row(),
                        _ann("it_2", "thanh", True, "explicit").as_row()])
    final = annotations.final_labels(labels, adj).set_index("item_id")
    assert final.loc["it_1", "source"] == "adjudicated" and final.loc["it_1", "spoiler"] == 1
    assert final.loc["it_3", "source"] == "agreed" and final.loc["it_4", "source"] == "single"
    bad = pd.DataFrame([_ann("it_1", "hieu", True, "subtle").as_row(),
                        _ann("it_2", "thanh", True, "explicit").as_row()])
    with pytest.raises(ValueError, match="who labelled it"):
        annotations.final_labels(labels, bad)


# ---------------------------------------------------------------- agreement

def test_fleiss_kappa_textbook_example():
    # Fleiss (1971) worked example as reproduced on Wikipedia: 10 items, 14 raters, kappa 0.210.
    counts = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0],
              [2, 2, 8, 1, 1], [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2],
              [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert agreement.fleiss_kappa(counts) == pytest.approx(0.210, abs=1e-3)


def test_fleiss_kappa_perfect_and_undefined():
    assert agreement.fleiss_kappa([[3, 0], [0, 3], [3, 0]]) == pytest.approx(1.0)
    assert np.isnan(agreement.fleiss_kappa([[3, 0], [3, 0]]))


def test_cohen_kappa_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 200)
    b = np.where(rng.random(200) < 0.7, a, rng.integers(0, 3, 200))
    assert agreement.cohen_kappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b))


def test_agreement_report_for_a_pilot():
    rng = np.random.default_rng(1)
    truth = rng.integers(0, 2, 60)
    rows = []
    for who in ["hieu", "thanh", "trung"]:
        noisy = np.where(rng.random(60) < 0.9, truth, 1 - truth)
        for i, v in enumerate(noisy):
            rows.append({"item_id": f"it_{i:010x}", "annotator": who, "spoiler": int(v),
                         "spoiler_type": "explicit" if v else "none"})
    report = agreement.agreement_report(pd.DataFrame(rows), "spoiler")
    assert report["all_annotators"]["n_items"] == 60 and report["all_annotators"]["n_raters"] == 3
    assert 0 < report["all_annotators"]["fleiss_kappa"] < 1
    assert set(report["pairwise"]) == {"hieu|thanh", "hieu|trung", "thanh|trung"}
    type_report = agreement.agreement_report(pd.DataFrame(rows), "spoiler_type")
    assert "fleiss_kappa" in type_report["all_annotators"]
