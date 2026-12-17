"""P8 annotation page (Streamlit).

Run (mock items, works today):
    streamlit run app/annotate.py -- --config configs/annotation_mock.yaml
Run a real batch (once its items exist):
    streamlit run app/annotate.py -- --config configs/annotation_pilot1.yaml

Blind by construction: items are read through spoiler_shield.audit.blinding.blind_view, which
refuses any column other than the visible ones, so no tag, stratum, model or score reaches the
page. Answers are saved as IDs and labels only, one CSV per annotator and batch.
"""
from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from spoiler_shield.audit import annotations as ann  # noqa: E402
from spoiler_shield.audit.assign import assign_all  # noqa: E402
from spoiler_shield.audit.blinding import blind_view  # noqa: E402
from spoiler_shield.audit.mock import mock_items  # noqa: E402
from spoiler_shield.audit.seeds import audit_seed  # noqa: E402
from spoiler_shield.runinfo import load_config, resolve_path  # noqa: E402
from spoiler_shield.tables import read_table  # noqa: E402

CONFIG_ENV = "SPOILER_ANNOTATION_CONFIG"
DEFAULT_CONFIG = "configs/annotation_mock.yaml"
YES, NO = "Yes", "No"
CONFIDENCE_LABELS = {1: "1 = a guess", 2: "2 = fairly sure", 3: "3 = certain"}


def config_path() -> Path:
    if os.environ.get(CONFIG_ENV):
        return Path(os.environ[CONFIG_ENV])
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args, _ = parser.parse_known_args()
    return resolve_path(args.config)


@st.cache_data(show_spinner=False)
def load_items(spec: str, mtime: float) -> pd.DataFrame:
    """Blind items; `mtime` only invalidates the cache when the file changes."""
    df = mock_items() if spec == "mock" else read_table(resolve_path(spec))
    return blind_view(df)


def load_queue(cfg: dict, item_ids: list[str], annotator: str) -> list[str]:
    """This annotator's items in their shuffled order."""
    spec = cfg.get("assignment")
    if spec:
        table = read_table(resolve_path(spec))
    else:  # no assignment file: everyone labels every item (pilot mode)
        table = assign_all(item_ids, cfg["annotators"], seed=audit_seed(f"assignment/{cfg['batch']}"))
    mine = table[table["annotator"] == annotator].sort_values("position")
    return mine["item_id"].astype(str).tolist()


def context_html(item: pd.Series) -> str:
    def line(text: str, cls: str) -> str:
        return f'<div class="{cls}">{html.escape(text)}</div>'

    marker_start = '<div class="edge">(start of review)</div>'
    marker_end = '<div class="edge">(end of review)</div>'
    parts = ["""<style>
      .ctx {color:#475569;margin:2px 0;padding:4px 8px;font-size:0.98rem}
      .tgt {background:#fef3c7;border-left:5px solid #b45309;margin:6px 0;padding:8px 10px;
            font-size:1.08rem;color:#0f172a}
      .edge {color:#94a3b8;font-style:italic;font-size:0.85rem;padding:0 8px}
    </style>"""]
    if not item["left1"]:
        parts.append(marker_start)
    else:
        if not item["left2"]:
            parts.append(marker_start)
        else:
            parts.append(line(item["left2"], "ctx"))
        parts.append(line(item["left1"], "ctx"))
    parts.append(line(item["target"], "tgt"))
    if not item["right1"]:
        parts.append(marker_end)
    else:
        parts.append(line(item["right1"], "ctx"))
        parts.append(line(item["right2"], "ctx") if item["right2"] else marker_end)
    return "\n".join(parts)


def main() -> None:
    st.set_page_config(page_title="Spoiler audit: annotation", layout="wide")
    cfg = load_config(config_path())
    batch = str(cfg["batch"])
    spec = str(cfg["items"])
    mtime = 0.0 if spec == "mock" else resolve_path(spec).stat().st_mtime
    items = load_items(spec, mtime)
    by_id = items.set_index("item_id")

    st.sidebar.title("Spoiler audit")
    st.sidebar.caption(f"Batch **{batch}** · guideline {cfg['guideline_version']}")
    annotator = st.sidebar.selectbox("Annotator", cfg["annotators"], index=None,
                                     placeholder="Choose your name")
    guideline = resolve_path(cfg.get("guideline", "audit/guideline.md"))
    if guideline.exists():
        with st.sidebar.expander("Annotation guideline"):
            st.markdown(guideline.read_text(encoding="utf-8"))
    if spec == "mock":
        st.warning("Mock mode: invented items, for trying the page. Answers go to "
                   f"`{cfg['output_dir']}`, not to the audit.")
    if annotator is None:
        st.info("Choose your name in the sidebar to start.")
        st.stop()

    queue = load_queue(cfg, items["item_id"].tolist(), annotator)
    unknown = [i for i in queue if i not in by_id.index]
    if unknown:
        st.error(f"{len(unknown)} assigned items are missing from the item file; stop and tell Hieu.")
        st.stop()
    if not queue:
        st.info("No items are assigned to you in this batch.")
        st.stop()

    out_file = ann.annotation_file(resolve_path(cfg["output_dir"]) / batch, annotator)
    done = ann.latest(ann.load([out_file])).set_index("item_id") if out_file.exists() else \
        pd.DataFrame(columns=list(ann.COLUMNS)).set_index("item_id")
    n_done = sum(i in done.index for i in queue)

    key = f"position::{batch}::{annotator}"
    if key not in st.session_state:
        st.session_state[key] = next((k for k, i in enumerate(queue) if i not in done.index),
                                     len(queue))
    pos = st.session_state[key]

    st.progress(n_done / len(queue), text=f"{n_done} of {len(queue)} labelled")
    nav_prev, nav_next, _ = st.columns([1, 1, 6])
    if nav_prev.button("◀ Previous", disabled=pos == 0):
        st.session_state[key] = pos - 1
        st.rerun()
    can_skip_ahead = pos < len(queue) and queue[pos] in done.index
    if nav_next.button("Next ▶", disabled=not can_skip_ahead):
        st.session_state[key] = pos + 1
        st.rerun()

    if pos >= len(queue):
        st.success(f"All {len(queue)} items in this batch are labelled. Thank you! "
                   "Use Previous to review an answer.")
        st.stop()

    item_id = queue[pos]
    item = by_id.loc[item_id]
    prev = done.loc[item_id] if item_id in done.index else None

    st.caption(f"Item {pos + 1} of {len(queue)} · {item_id}"
               + (" · already labelled; saving again replaces your answer" if prev is not None else ""))
    st.subheader(item["book_title"] or "(untitled book)")
    left, right = st.columns(2)
    with left:
        st.markdown("**Publisher description** (anything here is not a spoiler)")
        with st.container(height=200):
            st.write(item["description"] or "(no description)")
    with right:
        st.markdown("**Plot summary** (to check what really happens)")
        with st.container(height=200):
            st.write(item["plot_summary"] or "(no summary)")

    st.markdown("**Review excerpt**: judge the highlighted sentence; the others are context.")
    st.html(context_html(item))

    def prefill(options: list, value) -> int | None:
        return options.index(value) if value in options else None

    with st.form(key=f"form::{item_id}"):
        spoiler_options = [YES, NO]
        spoiler = st.radio("Is the highlighted sentence a spoiler?", spoiler_options,
                           index=prefill(spoiler_options, None if prev is None else
                                         (YES if int(prev["spoiler"]) == 1 else NO)),
                           horizontal=True, key=f"spoiler::{item_id}")
        types = list(ann.SPOILER_TYPES)
        kind = st.radio("If yes, which type?", types,
                        index=prefill(types, None if prev is None else prev["spoiler_type"]),
                        horizontal=True, key=f"type::{item_id}",
                        help="explicit: states it · subtle: hints at it · "
                             "context-dependent: reveals it only with the other sentences")
        conf_options = list(CONFIDENCE_LABELS.values())
        conf = st.radio("Confidence", conf_options,
                        index=None if prev is None else int(prev["confidence"]) - 1,
                        horizontal=True, key=f"conf::{item_id}")
        flag = st.checkbox("Not English, garbled, or not a sentence (still give your best label)",
                           value=bool(prev is not None and int(prev["flag_unreadable"]) == 1),
                           key=f"flag::{item_id}")
        submitted = st.form_submit_button("Save and next", type="primary")

    if submitted:
        problems = []
        if spoiler is None:
            problems.append("Choose Yes or No.")
        if spoiler == YES and kind is None:
            problems.append("Choose a type for a spoiler.")
        if conf is None:
            problems.append("Choose a confidence.")
        if problems:
            for p in problems:
                st.error(p)
            st.stop()
        record = ann.Annotation(
            item_id=item_id, annotator=annotator, spoiler=spoiler == YES,
            spoiler_type=kind if spoiler == YES else ann.NO_TYPE,
            confidence=conf_options.index(conf) + 1, flag_unreadable=bool(flag),
            guideline_version=str(cfg["guideline_version"]),
        )
        ann.append(out_file, record)
        labelled = set(done.index) | {item_id}
        st.session_state[key] = next((k for k in range(pos + 1, len(queue))
                                      if queue[k] not in labelled),
                                     next((k for k, i in enumerate(queue) if i not in labelled),
                                          len(queue)))
        st.rerun()


main()
