"""P10 demo helpers and page smoke test."""
from pathlib import Path

import numpy as np
import pytest

from spoiler_shield.demo import PlaceholderScorer, hide_by_budget, split_sentences

ROOT = Path(__file__).resolve().parents[1]


def test_split_sentences():
    text = "It starts well. Then he dies! Why? \n\nNew paragraph here. 3 stars."
    assert split_sentences(text) == ["It starts well.", "Then he dies!", "Why?",
                                     "New paragraph here.", "3 stars."]
    assert split_sentences("") == []
    assert split_sentences("e.g. this stays together") == ["e.g. this stays together"]


def test_hide_by_budget_never_exceeds_budget():
    scores = [0.1, 0.9, 0.5, 0.7, 0.2]
    assert hide_by_budget(scores, 0.4).tolist() == [False, True, False, True, False]
    assert hide_by_budget(scores, 0.0).sum() == 0
    assert hide_by_budget(scores, 0.19).sum() == 0   # 0.95 sentences rounds down to none
    assert hide_by_budget(scores, 1.0).all()
    with pytest.raises(ValueError):
        hide_by_budget(scores, 1.5)


def test_placeholder_is_labelled_as_not_a_model():
    s = PlaceholderScorer()
    assert s.is_model is False and "not a trained model" in s.name
    scores = s.score(["Nice cover.", "It turns out he dies in the end."])
    assert scores[1] > scores[0] == 0.0 and np.all((scores >= 0) & (scores < 1))


def test_demo_page_runs():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(ROOT / "app" / "demo.py"), default_timeout=30).run()
    assert not at.exception
    assert any("not a trained model" in w.value for w in at.warning)
    at.text_area[0].input("He dies. <script>alert(1)</script> Nice cover.").run()
    body = at.get("html")[0].proto.body
    assert "&lt;script&gt;" in body and "<script>" not in body
