"""P3 window tests on invented reviews; nothing comes from the corpus."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from spoiler_shield.data import context as cx
from spoiler_shield.data.splits import REVIEW_DISJOINT, LeakageError

REVIEWS = {"r1": ["One.", "Two  .", "Three.", "Four.", "Five."], "r2": ["Alone."],
           "r3": ["Spoilers ahead!", "He dies ."]}
TAGS = {"r1": [0, 1, 1, 0, 1], "r2": [0], "r3": [1, 1]}


class WordTokenizer:
    """One token per word, with the two attributes and the call that `assemble` uses."""
    cls_token_id, sep_token_id = -1, -2

    def __call__(self, texts, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [t.split() for t in texts]}


def _table(split="test", reviews=REVIEWS, tags=TAGS):
    return pd.DataFrame([
        {"sentence_id": f"{split}-{r}-{i}", "review_id": f"{split}-{r}", "work_id": f"w-{split}",
         "split": split, "split_hash": "h", "sentence_index": i, "n_sentences": len(s), "text": t,
         "n_chars": len(t), "tag": tags[r][i]}
        for r, s in reviews.items() for i, t in enumerate(s)])


def _build(df, split="test"):
    return cx.build_windows(df, split, "h", set(df["review_id"]))


def _row(windows, sentence_id):
    return windows.set_index("sentence_id").loc[sentence_id]


def test_neighbours_and_flags():
    w = _build(_table())
    assert w["sentence_id"].is_unique and len(w) == 8
    first, middle, last = (_row(w, f"test-r1-{i}") for i in (0, 2, 4))
    assert list(first[cx.VIEW_COLUMNS[2:]]) == ["", "", "One.", "Two.", "Three."]
    assert list(middle[cx.VIEW_COLUMNS[2:]]) == ["One.", "Two.", "Three.", "Four.", "Five."]
    assert list(last[cx.VIEW_COLUMNS[2:]]) == ["Three.", "Four.", "Five.", "", ""]
    only = _row(w, "test-r2-0")
    assert (only["left"], only["right"], only["has_left"], only["has_right"]) == ("", "", False, False)
    assert w["position"].tolist() == ["first", *["middle"] * 3, "last", "only", "first", "last"]
    assert w["tag_run"].tolist() == ["untagged", "start", "inside", "untagged", "start",
                                     "untagged", "start", "inside"]


def test_row_order_does_not_matter_and_the_hash_sees_changes():
    df = _table()
    a, b = _build(df), _build(df.sample(frac=1, random_state=1))
    assert cx.content_hash(a[cx.CONTEXT_COLUMNS]) == cx.content_hash(b[cx.CONTEXT_COLUMNS])
    assert cx.content_hash(a) != cx.content_hash(a.assign(tag=1 - a["tag"]))


def _set(df, i, column, value):
    df = df.copy()
    df.loc[i, column] = value
    return df


@pytest.mark.parametrize("change, message", [
    (lambda d: d.assign(split=REVIEW_DISJOINT), "expected only"),
    (lambda d: _set(d, 0, "split", "train"), "expected only"),
    (lambda d: d.assign(split_hash="old"), "split hash"),
    (lambda d: d[d["review_id"] != "test-r2"], "frozen sample"),
    (lambda d: d.drop(index=1), "incomplete"),
    (lambda d: d.drop(index=4), "incomplete"),
    (lambda d: _set(d, 1, "text", "  "), "empty sentence"),
    (lambda d: _set(d, 1, "text", "x (hide spoiler)]"), "site markup"),
])
def test_bad_tables_stop_the_build(change, message):
    df = _table()
    with pytest.raises(ValueError, match=message):
        cx.build_windows(change(df), "test", "h", set(df["review_id"]))


def test_the_review_disjoint_sample_is_refused_by_name():
    df = _table(REVIEW_DISJOINT)
    with pytest.raises(LeakageError, match="expected only"):
        _build(df, REVIEW_DISJOINT)


@pytest.mark.parametrize("sizes, kept", [
    ((5, 10, 5), (5, 5)),          # everything fits
    ((200, 24, 200), (50, 50)),    # equal shares of the 100 left
    ((200, 25, 200), (49, 50)),    # an odd token is not wasted
    ((10, 24, 200), (10, 90)),     # a short neighbour hands over its share
    ((200, 24, 10), (90, 10)),
    ((9, 124, 9), (0, 0)), ((9, 300, 9), (0, 0)),
])
def test_token_budget(sizes, kept):
    assert cx.fit(*sizes) == kept


def test_a_target_over_the_encoder_limit_is_an_error():
    assert cx.fit(1, 508, 1) == (0, 0)
    with pytest.raises(ValueError, match="limit"):
        cx.fit(1, 509, 1)


def _long(n, prefix):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_assembled_input():
    w = pd.DataFrame({"left": ["", _long(200, "l"), "a"], "right": ["b c", _long(200, "r"), "b"],
                      "target": ["t u", _long(24, "t"), _long(150, "t")]})
    out = cx.assemble(WordTokenizer(), w)
    assert out["input_ids"][0] == [-1, -2, "t", "u", -2, "b", "c", -2]  # target is second segment
    for i, target in enumerate(w["target"]):
        assert out["input_ids"][i][out["target_start"][i]:out["target_end"][i]] == target.split()
    cut = out["input_ids"][1]
    assert len(cut) == cx.MAX_LENGTH
    assert cut[1] == "l150" and cut[50] == "l199"  # the left neighbour loses its beginning
    assert cut[77] == "r0" and cut[126] == "r49"   # the right one loses its end
    assert out.loc[1, ["left_lost", "right_lost"]].tolist() == [150, 150]
    assert len(out["input_ids"][2]) == 154 and out["left_lost"][2] == 1  # grows to fit the target


def test_d1_is_the_same_template_with_empty_neighbours():
    w = _build(_table())
    d1 = cx.assemble(WordTokenizer(), w, context=False)
    blanked = cx.assemble(WordTokenizer(), w.assign(left="", right=""))
    pd.testing.assert_frame_equal(d1, blanked)


def test_reports():
    w = pd.DataFrame({"left": ["", _long(200, "l")], "right": ["b", "b"], "tag": [0, 1],
                      "target": ["t", _long(124, "t")], "position": ["first", "middle"]})
    r = cx.truncation_report(w, cx.assemble(WordTokenizer(), w)).set_index(["by", "group"])
    assert r.loc[("all", "all"), ["any_cut_pct", "neighbour_dropped_pct", "max"]].tolist() == [50, 50, 128]
    assert r.loc[("tag", "1"), "both_cut_pct"] == 100 and r.loc[("tag", "0"), "any_cut_pct"] == 0

    c = cx.context_report(_build(_table())).set_index("measure")
    assert c.loc["tagged | previous tagged", ["count", "of"]].tolist() == [2, 3]
    assert c.loc["starts a run | tagged", ["count", "of"]].tolist() == [3, 5]
    assert c.loc["single-sentence reviews", ["count", "of"]].tolist() == [1, 3]
    assert c.loc["'spoiler' in a neighbour | tagged", "count"] == 1
    assert c.loc["spacing cleaned | tagged", "count"] == 2


@pytest.fixture
def project(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "p3_context.py"
    spec = importlib.util.spec_from_file_location("p3_context", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "load_tokenizers", lambda specs: {k: WordTokenizer() for k in specs})

    tables = {s: _table(s) for s in ("train", "validation", "test")}
    for s, df in tables.items():
        df.to_parquet(tmp_path / f"{s}.parquet")
    pd.concat([d[["review_id", "work_id"]].drop_duplicates().assign(sample=s)
               for s, d in tables.items()]).to_csv(tmp_path / "reviews.csv", index=False)
    (tmp_path / "manifest.json").write_text(json.dumps({"split_hash": "h"}))
    pd.concat([tables["validation"], tables["test"]])[
        ["sentence_id", "split", "work_id", "tag", "n_chars", "split_hash"]
    ].to_parquet(tmp_path / "eval.parquet")
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump({
        "inputs": {**{s: str(tmp_path / f"{s}.parquet") for s in tables},
                   "split_manifest": str(tmp_path / "manifest.json"),
                   "frozen_reviews": str(tmp_path / "reviews.csv")},
        "outputs": {"tables_dir": str(tmp_path / "p3"), "stats_dir": str(tmp_path / "stats"),
                    "annotation_view": str(tmp_path / "p3/annotation_view.parquet"),
                    "eval_table": str(tmp_path / "eval.parquet")},
        "tokenizers": {"distilbert": {}}}))
    return tmp_path, lambda: script.main(["--config", str(config)])


def test_script_writes_everything_and_repeats_itself(project):
    tmp, run = project
    assert run() == 0
    manifest = json.loads((tmp / "stats/manifest.json").read_text())
    flags = pd.read_parquet(tmp / "eval.parquet")
    assert flags["position"].notna().all() and flags["tag_run"].notna().all()
    assert list(pd.read_parquet(tmp / "p3/annotation_view.parquet")) == cx.VIEW_COLUMNS
    assert list(pd.read_parquet(tmp / "p3/context_train.parquet")) == cx.CONTEXT_COLUMNS
    for path in (tmp / "stats").iterdir():
        assert "dies" not in path.read_text(encoding="utf-8")  # no text in committed files

    assert run() == 0  # a second run gives the same rows and does not duplicate the flags
    pd.testing.assert_frame_equal(pd.read_parquet(tmp / "eval.parquet"), flags)
    again = json.loads((tmp / "stats/manifest.json").read_text())
    assert again["content_hashes"] == manifest["content_hashes"]


def test_script_stops_when_the_evaluation_table_does_not_match(project):
    tmp, run = project
    pd.read_parquet(tmp / "eval.parquet").iloc[1:].to_parquet(tmp / "eval.parquet")
    with pytest.raises(ValueError, match="different sentences"):
        run()
    assert not (tmp / "p3").exists() and not (tmp / "stats").exists()
