"""Goodreads' own spoiler markup: strip it from sentences, and locate spans in the raw text.

The markup is the tagging mechanism itself, so any left in a sentence leaks a label. Only the
site's exact forms are touched. Reviewers' own warnings ("spoilers ahead", "I'll keep this
review spoiler-free") are ordinary text and stay.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

# "(view spoiler)", "(view spoiler)[", "(hide spoiler)", "(hide spoiler)]", "View Spoiler >>"
SITE_MARKUP = re.compile(
    r"\(\s*view\s+spoiler\s*\)\s*\[?"
    r"|\(\s*hide\s+spoiler\s*\)\s*\]?"
    r"|\bview\s+spoiler\s*(?:>>|»)",
    re.IGNORECASE,
)
# The pair that delimits a tagged span in the raw file.
_SPAN_MARKER = re.compile(r"\((view|hide) spoiler\)[\[\]]")
_NON_ALNUM = re.compile(r"[\W_]+")


def strip_markup(text: str) -> tuple[str, bool]:
    """Remove site markup. Returns (text, whether anything was removed); other text is untouched."""
    stripped, n = SITE_MARKUP.subn(" ", text)
    if not n:
        return text, False
    return " ".join(stripped.split()), True


def _letters(text: str) -> str:
    """Letters and digits only, after removing any site markup."""
    return _NON_ALNUM.sub("", strip_markup(text)[0])


@dataclass
class SpanCheck:
    """How one review's spoiler spans line up with its sentences."""
    aligned: bool
    n_unpaired: int = 0
    n_spans: int = 0
    n_start_mid: int = 0
    n_end_mid: int = 0
    n_either_mid: int = 0
    # Sentence indices that a span covers, wholly or partly.
    covered: list[int] = field(default_factory=list)


def has_span_markers(raw_text: str) -> bool:
    return _SPAN_MARKER.search(raw_text) is not None


def check_spans(raw_text: str, sentences: Sequence[str]) -> SpanCheck:
    """Compare the raw text's spoiler spans with sentence boundaries.

    Both sides are reduced to letters and digits, because the released sentences drop some
    punctuation and whitespace. A span starts (ends) mid-sentence when letters of the same
    sentence lie before (after) it. Reviews whose letters differ are reported as not aligned.
    """
    pieces, spans, n_unpaired = [], [], 0
    offset = pos = 0
    opened: int | None = None
    for m in _SPAN_MARKER.finditer(raw_text):
        piece = _letters(raw_text[pos:m.start()])
        pieces.append(piece)
        offset += len(piece)
        pos = m.end()
        if m.group(1) == "view":
            n_unpaired += opened is not None
            opened = offset
        elif opened is None:
            n_unpaired += 1
        else:
            if offset > opened:  # an empty span covers nothing
                spans.append((opened, offset))
            opened = None
    n_unpaired += opened is not None
    pieces.append(_letters(raw_text[pos:]))

    letters = [_letters(s) for s in sentences]
    if "".join(letters) != "".join(pieces):
        return SpanCheck(aligned=False, n_unpaired=n_unpaired)

    bounds = [0]
    for s in letters:
        bounds.append(bounds[-1] + len(s))
    edges = set(bounds)
    check = SpanCheck(aligned=True, n_unpaired=n_unpaired, n_spans=len(spans))
    covered: set[int] = set()
    for start, end in spans:
        start_mid, end_mid = start not in edges, end not in edges
        check.n_start_mid += start_mid
        check.n_end_mid += end_mid
        check.n_either_mid += start_mid or end_mid
        covered.update(i for i in range(len(letters)) if bounds[i] < end and bounds[i + 1] > start)
    check.covered = sorted(covered)
    return check
