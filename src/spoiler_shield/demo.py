"""P10 demo helpers: split a pasted review into sentences, pick what to hide at a budget.

The scorer is pluggable. Until an M0 checkpoint exists (P6) the demo uses PlaceholderScorer,
which is NOT a model: it is a fixed keyword rule so the page can be built and tried. The real
scorer must build its inputs with Thanh's P3 assembler, or the demo will score differently from
training (P3 risk note).
"""
from __future__ import annotations

import math
import re
from typing import Protocol, Sequence

import numpy as np

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Rough splitter: paragraph breaks, then ., ! or ? followed by a capital or digit.

    The corpus comes pre-split by the dataset authors, so this will not match their
    segmentation exactly; the demo says so.
    """
    sentences: list[str] = []
    for para in re.split(r"\n\s*\n|\r?\n", text or ""):
        para = para.strip()
        if para:
            sentences += [s.strip() for s in _SENTENCE_END.split(para) if s.strip()]
    return sentences


def hide_by_budget(scores: Sequence[float], budget: float) -> np.ndarray:
    """Hide the floor(budget * n) highest-scoring sentences; never more than the budget."""
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be in [0, 1]")
    scores = np.asarray(scores, dtype=float)
    hidden = np.zeros(scores.size, dtype=bool)
    k = math.floor(budget * scores.size + 1e-9)
    if k > 0:
        hidden[np.argsort(-scores, kind="stable")[:k]] = True
    return hidden


class Scorer(Protocol):
    name: str
    is_model: bool

    def score(self, sentences: Sequence[str]) -> np.ndarray: ...


class PlaceholderScorer:
    """NOT A MODEL. A fixed keyword rule, only so the page can be built before P6."""

    name = "placeholder keyword rule (not a trained model)"
    is_model = False
    CUES = ("dies", "died", "killed", "kills", "death", "ending", "ends with", "turns out",
            "twist", "reveal", "the killer", "murderer", "in the end", "finally", "spoiler")

    def score(self, sentences: Sequence[str]) -> np.ndarray:
        out = []
        for s in sentences:
            low = s.lower()
            hits = sum(cue in low for cue in self.CUES)
            out.append(1.0 - 0.5 ** hits if hits else 0.0)
        return np.asarray(out, dtype=float)
