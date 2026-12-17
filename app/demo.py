"""P10 demo (Streamlit): paste a review, see a score per sentence, blur the top ones at a budget.

Run:
    streamlit run app/demo.py

Today it runs with a placeholder keyword rule, clearly labelled, because no model exists yet.
Swap in the M0 checkpoint once P6 has one; its inputs must come from Thanh's P3 assembler.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

import streamlit as st  # noqa: E402

from spoiler_shield.demo import PlaceholderScorer, hide_by_budget, split_sentences  # noqa: E402

EXAMPLE = ("I picked this up on a whim. The first half is slow but the island setting is "
           "lovely. It turns out the lawyer was behind everything, which I did not see coming. "
           "Three stars from me.")


def main() -> None:
    st.set_page_config(page_title="Spoiler Shield demo", layout="centered")
    st.title("Spoiler Shield")
    scorer = PlaceholderScorer()
    if not scorer.is_model:
        st.warning(f"Scorer: **{scorer.name}**. Its numbers mean nothing yet; the trained model "
                   "replaces it after P6.")
    text = st.text_area("Paste a review", value=EXAMPLE, height=180)
    budget = st.slider("Hiding budget (share of sentences you accept to hide)", 0, 50, 20, 5,
                       format="%d%%") / 100
    reveal = st.toggle("Reveal hidden sentences")

    sentences = split_sentences(text)
    if not sentences:
        st.info("Paste some text to start.")
        return
    scores = scorer.score(sentences)
    hidden = hide_by_budget(scores, budget)
    st.caption(f"{len(sentences)} sentences · {int(hidden.sum())} hidden. The splitter is rough "
               "and does not match the corpus segmentation exactly.")
    blocks = ["<style>.s{padding:4px 8px;margin:3px 0;border-radius:4px}"
              ".h{filter:blur(5px);background:#fee2e2}.r{background:#fee2e2}"
              ".p{color:#64748b;font-size:0.8rem;margin-left:8px}</style>"]
    for sent, score, hide in zip(sentences, scores, hidden):
        cls = "s " + ("r" if reveal and hide else "h" if hide else "")
        blocks.append(f'<div class="{cls}">{html.escape(sent)}'
                      f'<span class="p">{score:.2f}</span></div>')
    st.html("\n".join(blocks))


main()
