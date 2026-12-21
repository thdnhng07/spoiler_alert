"""P1 tests. Every review here is invented; nothing comes from the corpus."""
import gzip
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from spoiler_shield.data.ingest import (
    IngestError, build_editions, build_works, pick_genre, read_records, write_corpus)
from spoiler_shield.data.markup import check_spans, strip_markup

ROOT = Path(__file__).resolve().parents[1]
GENRES = {"romance": ["romance"], "fantasy": ["fantasy", "magic"]}


@pytest.mark.parametrize("text, expected", [
    ("(view spoiler)", ""),
    ("(view spoiler)[The butler did it.", "The butler did it."),
    ("The butler did it. (hide spoiler)]", "The butler did it."),
    ("Click View Spoiler >> to read on", "Click to read on"),
])
def test_site_markup_is_stripped(text, expected):
    assert strip_markup(text) == (expected, True)


@pytest.mark.parametrize("text", [
    "I'll keep this review spoiler-free.", "Spoilers  ahead!", "Do not view spoiler tags.",
    "[sic] (really)",
])
def test_reviewer_text_is_unchanged(text):
    assert strip_markup(text) == (text, False)


def test_span_on_sentence_boundaries():
    c = check_spans("Good book. (view spoiler)[Ann dies. Bob too. (hide spoiler)] The end.",
                    ["Good book.", "Ann dies.", "Bob too.", "The end."])
    assert c.aligned and c.n_spans == 1 and c.n_either_mid == 0
    assert c.covered == [1, 2]


def test_span_inside_a_sentence():
    c = check_spans("I cried when (view spoiler)[Ann dies (hide spoiler)] at sea. Nice.",
                    ["I cried when Ann dies at sea.", "Nice."])
    assert (c.n_start_mid, c.n_end_mid, c.n_either_mid, c.covered) == (1, 1, 1, [0])


def test_dropped_punctuation_still_aligns():
    c = check_spans('Wow!! (view spoiler)[Ann dies?". (hide spoiler)]', ["Wow!", "Ann dies?"])
    assert c.aligned and c.n_either_mid == 0 and c.covered == [1]


def test_unpaired_empty_and_mismatched_spans():
    assert check_spans("A b. (view spoiler)[C d.", ["A b.", "C d."]).n_unpaired == 1
    assert check_spans("A b. (view spoiler)[ (hide spoiler)]", ["A b."]).n_spans == 0
    assert not check_spans("A b. (view spoiler)[C d. (hide spoiler)]", ["A b.", "X y."]).aligned


def _book(book_id, work_id, **kw):
    return {"book_id": book_id, "work_id": work_id, "title": f"T{book_id}", "description": "",
            "series": [], "popular_shelves": [], "ratings_count": "1", **kw}


def test_editions_and_works():
    books = [
        _book("1", "w1", ratings_count="100"),
        _book("2", "w1", description="A plot.", ratings_count="5", series=["s9"]),
        _book("3", "", ratings_count=""),
        _book("99", "w9"),  # not in the corpus
    ]
    ed = build_editions(books, {"1", "2", "3", "4"}, GENRES).set_index("book_id")
    assert ed["work_id"].to_dict() == {"1": "w1", "2": "w1", "3": "book:3", "4": "book:4"}
    assert ed["work_id_missing"].tolist() == [False, False, True, True]
    assert ed["in_book_file"].tolist() == [True, True, True, False]
    works = build_works(ed.reset_index()).set_index("work_id")
    assert len(works) == 3
    assert works.loc["w1", "description"] == "A plot."  # beats the more-rated empty edition


def test_genre():
    shelves = [{"name": "romance", "count": "3"}, {"name": "fantasy", "count": "2"},
               {"name": "magic", "count": "2"}, {"name": "to-read", "count": "900"}]
    assert pick_genre(shelves, GENRES) == "fantasy"
    assert pick_genre([{"name": "to-read", "count": "9"}], GENRES) == "unknown"


def _review(rid, sentences, book="1", user="u1"):
    return {"review_id": rid, "book_id": book, "user_id": user, "rating": 4,
            "timestamp": "2017-01-02", "has_spoiler": any(t for t, _ in sentences),
            "review_sentences": [list(s) for s in sentences]}


REVIEWS = [
    _review("r1", [(0, "Good book."), (1, "Ann dies."), (0, "The end.")]),
    _review("r2", [(0, "(view spoiler)")], book="2", user="u2"),
    _review("r3", [(0, "Good book."), (1, "I cried when Ann dies at sea.")], book="3"),
]
RAW = [
    {"review_id": "r1", "review_text": "Good book. (view spoiler)[Ann dies. (hide spoiler)] The end."},
    {"review_id": "r2", "review_text": "(view spoiler)"},
    {"review_id": "r3",
     "review_text": "Good book. I cried when (view spoiler)[Ann dies (hide spoiler)] at sea."},
]


def _write(tmp_path, reviews=REVIEWS, raw=RAW, chunk_rows=2):
    paths = {f"{n}_path": tmp_path / f"{n}.parquet" for n in ("sentences", "reviews", "segmentation")}
    counts = write_corpus(reviews, raw, {"1": "w1", "2": "w1", "3": "w3"},
                          chunk_rows=chunk_rows, **paths)
    return counts, paths


def test_write_corpus(tmp_path):
    counts, paths = _write(tmp_path)
    s = pd.read_parquet(paths["sentences_path"])
    assert s["sentence_id"].tolist() == ["r1_0", "r1_1", "r1_2", "r2_0", "r3_0", "r3_1"]
    assert s["tag"].tolist() == [0, 1, 0, 0, 0, 1]
    assert s["rel_position"].tolist() == [0.0, 0.5, 1.0, 0.0, 0.0, 1.0]
    assert s.loc[3, "text"] == "" and s.loc[3, "markup_stripped"]  # kept, never dropped
    assert s.loc[0, "text_hash"] == s.loc[4, "text_hash"]
    assert counts == {"markup_stripped": 1, "empty_after_strip": 1, "raw_out_of_order": 0,
                      "reviews": 3, "sentences": 6, "reviews_with_markers": 2}
    assert not list(tmp_path.glob("*.part"))


def test_chunk_size_does_not_change_the_table(tmp_path):
    for n in (1, 100):
        (tmp_path / str(n)).mkdir()
        _write(tmp_path / str(n), chunk_rows=n)
    a, b = (pd.read_parquet(tmp_path / str(n) / "sentences.parquet") for n in (1, 100))
    pd.testing.assert_frame_equal(a, b)


def test_neighbouring_raw_records_swapped(tmp_path):
    swapped, in_order = tmp_path / "swapped", tmp_path / "in_order"
    swapped.mkdir()
    in_order.mkdir()
    counts, _ = _write(swapped, raw=[RAW[0], RAW[2], RAW[1]])
    _write(in_order)
    assert counts["raw_out_of_order"] == 1 and counts["reviews_with_markers"] == 2
    for name in ("sentences", "reviews", "segmentation"):
        pd.testing.assert_frame_equal(pd.read_parquet(swapped / f"{name}.parquet"),
                                      pd.read_parquet(in_order / f"{name}.parquet"))


def test_displaced_further_than_the_window(tmp_path):
    with pytest.raises(IngestError, match="within 1 records"):
        write_corpus(REVIEWS, [RAW[1], RAW[2], RAW[0]], {"1": "w1", "2": "w1", "3": "w3"},
                     reorder_window=1, **{f"{n}_path": tmp_path / f"{n}.parquet"
                                          for n in ("sentences", "reviews", "segmentation")})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("reviews, raw", [
    (REVIEWS, RAW[:2]), (REVIEWS[:2], RAW), (REVIEWS, [RAW[0], RAW[1], RAW[1]]),
    ([REVIEWS[0], REVIEWS[0]], [RAW[0], RAW[0]]),
])
def test_inconsistent_files_stop_and_leave_nothing(tmp_path, reviews, raw):
    with pytest.raises(IngestError):
        _write(tmp_path, reviews, raw)
    assert not list(tmp_path.iterdir())


def test_truncated_download_is_an_error(tmp_path):
    whole = gzip.compress(b'{"a": 1}\n' * 5000)
    path = tmp_path / "x.json.gz"
    path.write_bytes(whole[:-12])
    with pytest.raises(EOFError):
        list(read_records(path))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts_end_to_end(tmp_path, capsys):
    def dump(name, records):
        with gzip.open(tmp_path / name, "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)

    dump("s.json.gz", REVIEWS)
    dump("r.json.gz", RAW)
    dump("b.json.gz", [_book("1", "w1"), _book("2", "w1", description="Plot."), _book("3", "w3")])
    cfg = yaml.safe_load((ROOT / "configs/p1_ingest.yaml").read_text(encoding="utf-8"))
    cfg["inputs"] = {"reviews": str(tmp_path / "s.json.gz"), "reviews_raw": str(tmp_path / "r.json.gz"),
                     "books": str(tmp_path / "b.json.gz")}
    cfg["outputs"] = {k: str(tmp_path / "out" / Path(v).name) for k, v in cfg["outputs"].items()}
    cfg["expected"] = {"reviews": 3, "books": 3, "users": 2, "sentences": 7, "tagged_pct": 33.33}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert _load("p1_ingest").main(["--config", str(path)]) == 0
    assert _load("p1_stats").main(["--config", str(path)]) == 0
    assert "explain each difference" in capsys.readouterr().out

    stats = Path(cfg["outputs"]["stats_dir"])
    counts = pd.read_csv(stats / "corpus_counts.csv").set_index("quantity")
    assert counts["matches"].to_dict() == {
        "reviews": True, "books": True, "users": True, "sentences": False, "tagged_pct": True}
    assert counts.loc["sentences", "difference"] == -1
    facts = pd.read_csv(stats / "corpus_facts.csv").set_index("quantity")["value"]
    assert facts["works"] == 2 and facts["duplicate_sentences"] == 1
    assert facts["spans_checked"] == 2 and facts["spans_either_mid_sentence_pct"] == 50
    assert facts["covered_sentences_untagged"] == 0 and facts["tagged_sentences_outside_spans"] == 0
    position = pd.read_csv(stats / "tag_rate_by_position.csv")
    assert position["sentences"].sum() == 5  # the single-sentence review is left out
    # Nothing committed may hold text or IDs.
    committed = "".join(p.read_text(encoding="utf-8") for p in stats.glob("*.csv"))
    assert "Ann" not in committed and "r1" not in committed and "u1" not in committed
