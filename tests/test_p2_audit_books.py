"""Audit-book tests on invented data: summary matching and eligibility."""
import gzip
import json

import pandas as pd
import pytest

from spoiler_shield.data import audit_books as ab


@pytest.mark.parametrize("title, key", [
    ("The Fire (Graceling Realm, #2)", "fire"),
    ("Café & Crème", "cafe and creme"),
    ("Ender\u2019s Game", "enders game"),
    ("A Game of Thrones: The Graphic Novel", "game of thrones the graphic novel"),
    ("Emma (Graphic Novel)", "emma graphic novel"),
    (None, ""), (float("nan"), ""),  # pandas 3 reads a missing string as nan
])
def test_title_key(title, key):
    assert ab.title_key(title) == key


def test_author_keys():
    assert ab.author_keys("George R.R. Martin") == ab.author_keys("George R. R. Martin")
    assert ab.author_keys("Bo Lee, Al Ray Jr. and C. Sand") == {("lee", "b"), ("ray", "a"), ("sand", "c")}
    assert ab.author_keys(None) == ab.author_keys(float("nan")) == set()


def _match(editions, summaries):
    return ab.match_summaries(pd.DataFrame(editions, columns=["work_id", "title", "author"]),
                              pd.DataFrame(summaries, columns=["title", "author", "summary"]))


def test_title_alone_is_not_a_match():
    out = _match([("1", "Hunger (Riders, #1)", "Jo Kess"), ("2", "Red", "Ann Poe"), ("3", "Red", None)],
                 [("Hunger", "Knut Ham", "wrong book"), ("Red", None, "no author"),
                  ("Red", "Ann Poe", " right&nbsp;one ")])
    assert out.to_dict("records") == [{"work_id": "2", "plot_summary": "right\u00a0one"}]


def test_several_editions_are_one_match_and_ambiguous_ones_are_dropped():
    out = _match([("1", "Red", "Ann Poe"), ("1", "The Red", "Ann Poe"),  # two editions
                  ("2", "Blue", "Bo Lee"),                               # two summaries
                  ("3", "Sky", "Cy Day"), ("4", "Sky", "Cy Day")],       # two works
                 [("Red", "Ann Poe", "r"), ("Blue", "Bo Lee", "b1"), ("Blue", "Bo Lee", "b2"),
                  ("Sky", "Cy Day", "s")])
    assert out["work_id"].tolist() == ["1"]


def test_eligibility():
    matched = pd.DataFrame({"work_id": list("abcde"), "plot_summary": ["w " * 5] * 3 + ["w", "w " * 5]})
    works = pd.DataFrame({"work_id": list("abcde"), "genre": "g",
                          "split": ["test", "validation", "test", "test", "test"]})
    sentences = pd.Series(list("aaabbbcddd" + "eee"))
    out = ab.choose_audit_books(matched, works, sentences, set("abcd"), 3, 5)
    # b: validation; c: too few sentences; d: short summary; e: no description
    assert out.to_dict("records") == [{"work_id": "a", "genre": "g", "n_sentences": 3, "summary_words": 5}]


def test_only_main_authors_of_wanted_books_are_read(tmp_path):
    path = tmp_path / "books.json.gz"
    books = [{"book_id": b, "authors": [{"author_id": b + "0", "role": ""},
                                        {"author_id": b + "1", "role": "Illustrator"}]} for b in "12"]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(b) + "\n" for b in books)
    assert ab.edition_authors(path, ["2"]).values.tolist() == [["2", "20"]]
    names = tmp_path / "authors.json.gz"
    with gzip.open(names, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps({"author_id": i, "name": "N" + i}) + "\n" for i in ("20", "99"))
    assert ab.author_names(names, ["20"]) == {"20": "N20"}


def test_list_hash_ignores_order():
    assert ab.list_hash(["2", "1"]) == ab.list_hash(["1", "2"]) != ab.list_hash(["1", "3"])
