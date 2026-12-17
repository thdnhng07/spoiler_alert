"""P7: tag-based ranking metrics.

Every function takes
    y   0/1 tags (1 = the reviewer tagged the sentence as a spoiler)
    s   model scores, higher = more likely a spoiler
    w   optional non-negative weight per sentence; None means weight 1 for every sentence.
        The book bootstrap uses w = number of times the sentence's book was drawn.

A sentence is flagged (hidden) when its score is >= the threshold. Sentences with tied scores are
always flagged together, so every operating point is a distinct score value. This is the same
convention as scikit-learn's precision_recall_curve and average_precision_score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NAN = float("nan")
_RECALL_TOL = 1e-9


def _check(y, s, lengths=None):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if y.ndim != 1 or s.shape != y.shape:
        raise ValueError("y and s must be 1-D arrays of the same length")
    if y.size == 0:
        raise ValueError("empty input")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must contain only 0 and 1")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    if lengths is not None:
        lengths = np.asarray(lengths, dtype=float)
        if lengths.shape != y.shape or not np.isfinite(lengths).all() or (lengths < 0).any():
            raise ValueError("lengths must be finite, non-negative and match y")
    return y.astype(float), s, lengths


@dataclass(frozen=True, eq=False)
class Curve:
    """Weighted counts at every distinct threshold, from the highest score down."""

    thresholds: np.ndarray        # score of each tie group, decreasing
    tp: np.ndarray                # weighted tagged sentences flagged at that threshold
    flagged: np.ndarray           # weighted sentences flagged
    flagged_len: np.ndarray | None  # weighted text length flagged (None without lengths)
    total_pos: float
    total: float
    total_len: float | None

    @property
    def base_rate(self) -> float:
        return self.total_pos / self.total if self.total > 0 else NAN

    def average_precision(self) -> float:
        """Sum over thresholds of (recall gain) x precision; NaN when nothing is tagged."""
        if self.total_pos <= 0:
            return NAN
        precision = np.divide(self.tp, self.flagged, out=np.zeros_like(self.tp),
                              where=self.flagged > 0)
        recall_gain = np.diff(self.tp, prepend=0.0) / self.total_pos
        return float(np.sum(recall_gain * precision))

    def _index_at(self, threshold: float) -> int:
        """Index of the lowest tie group still flagged at `threshold`, or -1 if none is."""
        return int(np.searchsorted(-self.thresholds, -threshold, side="right")) - 1

    def _summary(self, k: int) -> dict[str, float]:
        tp = float(self.tp[k]) if k >= 0 else 0.0
        flagged = float(self.flagged[k]) if k >= 0 else 0.0
        if self.flagged_len is None or not self.total_len:
            text_share = NAN
        else:
            text_share = (float(self.flagged_len[k]) if k >= 0 else 0.0) / self.total_len
        denom = flagged + self.total_pos
        return {
            "precision": tp / flagged if flagged > 0 else NAN,
            "recall": tp / self.total_pos if self.total_pos > 0 else NAN,
            "f1": 2.0 * tp / denom if denom > 0 else NAN,
            "hidden_share_sentences": flagged / self.total if self.total > 0 else NAN,
            "hidden_share_text": text_share,
        }

    def at_threshold(self, threshold: float) -> dict[str, float]:
        """Precision, recall, F1 and the share hidden when flagging score >= threshold."""
        return self._summary(self._index_at(threshold))

    def at_recall(self, target: float) -> dict[str, float]:
        """The highest threshold whose recall reaches `target`, and what it hides."""
        if not 0.0 < target <= 1.0:
            raise ValueError("recall target must be in (0, 1]")
        if self.total_pos <= 0:
            return {"threshold": NAN, **self._summary(-1), "recall": NAN}
        reached = np.flatnonzero(self.tp / self.total_pos >= target - _RECALL_TOL)
        k = int(reached[0])
        return {"threshold": float(self.thresholds[k]), **self._summary(k)}

    def max_f1(self) -> dict[str, float]:
        """The threshold with the highest F1; ties go to the highest threshold."""
        if self.total_pos <= 0:
            raise ValueError("cannot choose a threshold: no tagged sentence")
        f1 = 2.0 * self.tp / (self.flagged + self.total_pos)
        k = int(np.argmax(f1))
        return {"threshold": float(self.thresholds[k]), **self._summary(k)}


@dataclass(frozen=True, eq=False)
class Ranking:
    """One model's scores on one set of sentences, sorted once from highest to lowest.

    Sorting is the only O(n log n) step. `curve` recomputes every count for new weights in O(n),
    which keeps a book bootstrap with 1,000 resamples fast.
    """

    order: np.ndarray        # sentence indices, highest score first (stable for ties)
    ends: np.ndarray         # sorted position of the last sentence of each tie group
    thresholds: np.ndarray   # score of each tie group, decreasing
    y_sorted: np.ndarray
    len_sorted: np.ndarray | None

    @classmethod
    def from_scores(cls, y, s, lengths=None) -> "Ranking":
        y, s, lengths = _check(y, s, lengths)
        order = np.argsort(-s, kind="stable")
        s_sorted = s[order]
        ends = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
        return cls(order=order, ends=ends, thresholds=s_sorted[ends], y_sorted=y[order],
                   len_sorted=None if lengths is None else lengths[order])

    def curve(self, w=None) -> Curve:
        if w is None:
            ws = np.ones(self.order.size)
        else:
            w = np.asarray(w, dtype=float)
            if w.shape != self.order.shape or (w < 0).any():
                raise ValueError("weights must be non-negative and match the scores")
            ws = w[self.order]
        cum_w = np.cumsum(ws)
        cum_tp = np.cumsum(ws * self.y_sorted)
        flagged_len = total_len = None
        if self.len_sorted is not None:
            cum_len = np.cumsum(ws * self.len_sorted)
            flagged_len, total_len = cum_len[self.ends], float(cum_len[-1])
        return Curve(thresholds=self.thresholds, tp=cum_tp[self.ends], flagged=cum_w[self.ends],
                     flagged_len=flagged_len, total_pos=float(cum_tp[-1]),
                     total=float(cum_w[-1]), total_len=total_len)


# Convenience functions for one-off use; the P7 engine works with Ranking and Curve directly.

def average_precision(y, s, w=None) -> float:
    return Ranking.from_scores(y, s).curve(w).average_precision()


def ap_lift(y, s, w=None) -> float:
    """AP divided by the tag rate (the AP of a random ranking)."""
    c = Ranking.from_scores(y, s).curve(w)
    base = c.base_rate
    return c.average_precision() / base if base > 0 else NAN


def select_threshold_max_f1(y_val, s_val) -> float:
    """Threshold with the highest F1. Call it on validation tags only (CLAUDE.md)."""
    return Ranking.from_scores(y_val, s_val).curve().max_f1()["threshold"]


def select_threshold_for_recall(y_val, s_val, target: float = 0.9) -> float:
    """Highest threshold reaching `target` recall. Call it on validation tags only."""
    return Ranking.from_scores(y_val, s_val).curve().at_recall(target)["threshold"]


def metrics_at_threshold(y, s, threshold: float, lengths=None, w=None) -> dict[str, float]:
    return Ranking.from_scores(y, s, lengths).curve(w).at_threshold(threshold)


def hidden_share_at_recall(y, s, target: float = 0.9, lengths=None, w=None) -> dict[str, float]:
    """Share of sentences (and of text, given lengths) hidden to reach `target` recall."""
    return Ranking.from_scores(y, s, lengths).curve(w).at_recall(target)
