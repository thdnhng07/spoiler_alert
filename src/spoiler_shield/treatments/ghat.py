"""P5: the tag-likelihood score g-hat and the sets of untagged sentences built from it.

g-hat estimates P(tagged | sentence) from SBERT vectors with logistic regression. Unlike the P4
baselines it is fitted without class weights, so that its values stay on the probability scale:
F and the provisional c-hat compare g-hat against the mean g-hat of tagged sentences, which only
makes sense for calibrated probabilities. C is chosen on validation log loss for the same reason.

On training sentences g-hat is cross-fitted: each sentence is scored by a model that never saw
its work (GroupKFold by work_id). Everything here uses training tags only.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from spoiler_shield.data.splits import random_order


def make_model(c: float, max_iter: int = 2000) -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="lbfgs", max_iter=max_iter))


def select_c(x_train, y_train, x_val, y_val, grid: Sequence[float]) -> tuple[float, pd.DataFrame]:
    """One model per C on train; the lowest validation log loss wins (ties: smaller C)."""
    rows = []
    for c in sorted(grid):
        p = make_model(c).fit(x_train, y_train).predict_proba(x_val)[:, 1]
        rows.append({"C": c, "validation_log_loss": log_loss(y_val, p),
                     "validation_brier": brier_score_loss(y_val, p),
                     "validation_ap": average_precision_score(y_val, p),
                     "validation_mean_g": float(p.mean())})
    table = pd.DataFrame(rows)
    best = float(table.loc[table["validation_log_loss"].idxmin(), "C"])
    table["selected"] = table["C"] == best
    return best, table


def cross_fit(x, y, groups, c: float, n_folds: int) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold g-hat for every row, and the fold that scored it. No work is in two folds."""
    g = np.full(len(y), np.nan)
    fold = np.full(len(y), -1, dtype=np.int8)
    for k, (fit_rows, held) in enumerate(GroupKFold(n_splits=n_folds).split(x, y, groups)):
        g[held] = make_model(c).fit(x[fit_rows], y[fit_rows]).predict_proba(x[held])[:, 1]
        fold[held] = k
    return g, fold


def top_untagged(ids: pd.Series, g: np.ndarray, tag: np.ndarray, share: float) -> np.ndarray:
    """The int(share * untagged) untagged rows with the highest g-hat; ties broken by sentence_id."""
    untagged = np.flatnonzero(tag == 0)
    n = int(share * len(untagged))
    order = np.lexsort((ids.to_numpy()[untagged].astype(str), -g[untagged]))
    mask = np.zeros(len(tag), dtype=bool)
    mask[untagged[order[:n]]] = True
    return mask


def random_untagged(ids: pd.Series, tag: np.ndarray, n: int, label: str) -> np.ndarray:
    """n untagged rows in a reproducible random order (seeded by a text label, as in P2)."""
    untagged = np.flatnonzero(tag == 0)
    order = np.argsort(random_order(ids.to_numpy()[untagged], label), kind="stable")
    mask = np.zeros(len(tag), dtype=bool)
    mask[untagged[order[:n]]] = True
    return mask


def provisional_c(g: np.ndarray, tag: np.ndarray) -> float:
    """Elkan and Noto's estimator of c = P(tagged | spoiler): the mean g-hat over tagged rows.

    Valid only if tagging is at random among spoilers (SCAR); the audit replaces it.
    """
    return float(g[tag == 1].mean())


def flagged(g: np.ndarray, tag: np.ndarray) -> np.ndarray:
    """F: untagged rows whose g-hat is above the mean g-hat of tagged rows."""
    return (tag == 0) & (g > provisional_c(g, tag))


def overlap(a: np.ndarray, b: np.ndarray) -> dict[str, float | int]:
    both = int((a & b).sum())
    return {"both": both, "share_of_first": both / max(int(a.sum()), 1),
            "share_of_second": both / max(int(b.sum()), 1)}
