"""P3 spacing clean-up tests. Every sentence here is invented; nothing comes from the corpus."""
import re

import pytest

from spoiler_shield.data.spacing import SPACING_TRACE, clean_spacing

CLEANED = [
    ("He dies  at the end .", "He dies at the end."),
    ("  Ann\tleaves\nBob ", "Ann leaves Bob"),
    ("Really ?! Yes , really ; truly : yes", "Really?! Yes, really; truly: yes"),
    ("And then . . .", "And then..."),
    ("The twin ( the older one ) did it .", "The twin (the older one) did it."),
    ("She [ the maid ] lied ( again ) .", "She [the maid] lied (again)."),
    ("Empty ( ) brackets", "Empty () brackets"),
]
UNCHANGED = [
    # emoticons keep their space, with or without one inside
    "Loved it :) so much", "I cried :( so sad", "Oh no :-( poor Ann", "Bob :'( why",
    "Nice ;) indeed", "Good: ) really", "Meh :/ whatever",
    # punctuation that starts a word
    "He waited ...and waited", "It cost .99 cents",
    # ordinary text
    '"Wow," she said (twice).', "Spoilers ahead!", "Well - maybe -- not", "",
]
ALL = [before for before, _ in CLEANED] + UNCHANGED


@pytest.mark.parametrize("before, after", CLEANED)
def test_traces_are_removed(before, after):
    assert clean_spacing(before) == after


@pytest.mark.parametrize("text", UNCHANGED)
def test_emoticons_and_ordinary_text_are_unchanged(text):
    assert clean_spacing(text) == text


@pytest.mark.parametrize("marked", [
    "I cried when (view spoiler)[Ann dies (hide spoiler)].",
    "I cried when (view spoiler)[ Ann dies(hide spoiler)] .",
    "I cried when (view spoiler)[ Ann dies. (hide spoiler)]",
])
def test_a_cut_marker_leaves_no_trace(marked):
    """A tagged sentence must end up identical to the same sentence written without a marker."""
    cut = re.sub(r"\((?:view|hide) spoiler\)[\[\]]", "", marked)
    assert SPACING_TRACE.search(cut) or cut != cut.strip()
    assert clean_spacing(cut) == "I cried when Ann dies."


@pytest.mark.parametrize("text", ALL)
def test_only_whitespace_changes_and_a_second_pass_changes_nothing(text):
    cleaned = clean_spacing(text)
    assert "".join(cleaned.split()) == "".join(text.split())
    assert clean_spacing(cleaned) == cleaned
    assert not SPACING_TRACE.search(cleaned)


@pytest.mark.parametrize("text", ALL)
def test_word_and_punctuation_split_is_unchanged(text):
    """DistilBERT splits on spaces and around every punctuation mark, so its input must not move.

    scripts/p3_context.py counts the changes with the real tokenizers (results/p3/spacing_tokens.csv).
    """
    def split(s):
        return re.findall(r"[^\W_]+|[^\w\s]|_", s)
    assert split(clean_spacing(text)) == split(text)
