"""The spacing clean-up shared by everything that reads sentence text (P3 plan, section 4).

Cutting out Goodreads' spoiler markers left double spaces and spaces before punctuation, mostly
in tagged sentences. Some tokenizers see those traces, so left alone they leak the label. Only
whitespace changes here: every letter, digit and punctuation mark stays.
"""
from __future__ import annotations

import re

# Recorded in P3's manifest. Raise it when the rule changes: tables built before are then stale.
SPACING_VERSION = 1

# The two traces of a cut marker. No cleaned text may match (P3's leakage gate).
SPACING_TRACE = re.compile(r"\s\s|\s[.,!?;:]+(?:\s|$)")

# Only punctuation that ends a word, so " :)", " ...and" and " .99" keep their space.
_BEFORE_PUNCTUATION = re.compile(r"\s+([.,!?;:]+)(?=\s|$)")
# A bracket after one of these is the mouth of an emoticon, as in ": )", ":( " or ":'( ".
_NOT_EMOTICON = r"(?<![:;=8\-'])"
_BEFORE_CLOSING = re.compile(_NOT_EMOTICON + r"\s+([)\]])")
_AFTER_OPENING = re.compile(_NOT_EMOTICON + r"([(\[])\s+")


def clean_spacing(text: str) -> str:
    """Remove the spacing traces of cut markers. Changes whitespace only."""
    text = " ".join(text.split())
    text = _BEFORE_PUNCTUATION.sub(r"\1", text)
    text = _BEFORE_CLOSING.sub(r"\1", text)
    return _AFTER_OPENING.sub(r"\1", text)
