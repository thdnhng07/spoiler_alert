"""P8 annotation page: runs in mock mode, stays blind, saves IDs and labels only."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

st_testing = pytest.importorskip("streamlit.testing.v1")

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "annotate.py")


@pytest.fixture
def mock_config(tmp_path, monkeypatch):
    cfg = {"stage": "P8", "batch": "mock", "items": "mock", "assignment": None,
           "output_dir": str(tmp_path / "answers"), "guideline": "audit/guideline.md",
           "guideline_version": "v0-test", "annotators": ["hieu", "thanh"]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("SPOILER_ANNOTATION_CONFIG", str(path))
    return tmp_path


def page_text(at) -> str:
    parts = [m.value for m in at.markdown] + [s.value for s in at.subheader]
    parts += [c.value for c in at.caption] + [h.proto.body for h in at.get("html")]
    return "\n".join(str(p) for p in parts)


def test_page_asks_for_a_name_first(mock_config):
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Choose your name" in i.value for i in at.info)


def test_label_one_item_and_save(mock_config):
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.selectbox[0].select("hieu").run()
    assert not at.exception
    text = page_text(at)
    # Blind: nothing about tags, strata, models or scores is on the page.
    for word in ("stratum", "g_hat", "inclusion", "tagged by"):
        assert word not in text.lower()

    # Saving with nothing chosen is refused.
    submit = [b for b in at.button if b.proto.label == "Save and next"][0]
    submit.click().run()
    assert any("Choose Yes or No" in e.value for e in at.error)

    at.radio[0].set_value("Yes")
    at.radio[1].set_value("subtle")
    at.radio[2].set_value("2 = fairly sure")
    [b for b in at.button if b.proto.label == "Save and next"][0].click().run()
    assert not at.exception

    saved = pd.read_csv(mock_config / "answers" / "mock" / "hieu.csv")
    assert len(saved) == 1
    row = saved.iloc[0]
    assert row["spoiler"] == 1 and row["spoiler_type"] == "subtle" and row["confidence"] == 2
    assert row["annotator"] == "hieu" and row["guideline_version"] == "v0-test"
    assert set(saved.columns) == {"item_id", "annotator", "spoiler", "spoiler_type", "confidence",
                                  "flag_unreadable", "guideline_version", "saved_utc"}
    assert row["item_id"].startswith("it_")
    assert any("1 of" in str(p.proto.text) for p in at.get("progress"))


def _file_config(tmp_path, monkeypatch, items: pd.DataFrame):
    items_path = tmp_path / "items.jsonl"
    items.to_json(items_path, orient="records", lines=True)
    cfg = {"stage": "P8", "batch": "t", "items": str(items_path), "assignment": None,
           "output_dir": str(tmp_path / "answers"), "guideline_version": "v0-test",
           "annotators": ["hieu"]}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("SPOILER_ANNOTATION_CONFIG", str(tmp_path / "cfg.yaml"))


def test_review_text_is_escaped(tmp_path, monkeypatch):
    from spoiler_shield.audit.mock import mock_items
    items = mock_items().head(1).copy()
    items["target"] = "He <b>dies</b> & <script>alert(1)</script>"
    _file_config(tmp_path, monkeypatch, items)
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.selectbox[0].select("hieu").run()
    assert not at.exception
    body = at.get("html")[0].proto.body
    assert "&lt;script&gt;" in body and "<script>" not in body and "&lt;b&gt;dies" in body


def test_page_refuses_items_with_a_tag_column(tmp_path, monkeypatch):
    from spoiler_shield.audit.mock import mock_items
    items = mock_items()
    items["tag"] = 1
    _file_config(tmp_path, monkeypatch, items)
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    assert at.exception and "must not see" in at.exception[0].value
