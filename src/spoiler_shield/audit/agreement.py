"""P8: inter-annotator agreement (Fleiss' kappa for the pilot gate, Cohen's kappa per pair).

The pilot gate in the plan is Fleiss' kappa >= 0.6 on the spoiler yes/no label, with every
annotator labelling every pilot item. For double-labelled audit items (two annotators each),
Fleiss' kappa with two raters per item is reported, plus Cohen's kappa for each pair.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def fleiss_kappa(counts) -> float:
    """counts[i, j] = number of raters who put item i in category j; same total for every item."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[0] == 0:
        raise ValueError("counts must be a non-empty items x categories matrix")
    n = counts.sum(axis=1)
    if not np.allclose(n, n[0]) or n[0] < 2:
        raise ValueError("every item needs the same number of raters, at least two")
    n = n[0]
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = (np.square(counts).sum(axis=1) - n) / (n * (n - 1))
    p_bar, p_e = p_i.mean(), np.square(p_j).sum()
    if np.isclose(p_e, 1.0):
        return float("nan")  # everyone used one category: kappa is undefined
    return float((p_bar - p_e) / (1.0 - p_e))


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be non-empty and the same length")
    cats = np.union1d(a, b)
    p_o = float(np.mean(a == b))
    p_e = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    if np.isclose(p_e, 1.0):
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


def _counts(labels: pd.DataFrame, column: str, items) -> np.ndarray:
    sub = labels[labels["item_id"].isin(items)]
    table = pd.crosstab(sub["item_id"], sub[column].astype(str))
    return table.to_numpy()


def agreement_report(labels: pd.DataFrame, column: str = "spoiler") -> dict:
    """Agreement on `column` from the latest labels (one row per item and annotator)."""
    per_item = labels.groupby("item_id")["annotator"].nunique()
    annotators = sorted(labels["annotator"].unique())
    report: dict = {"column": column, "annotators": annotators}

    everyone = per_item.index[per_item == len(annotators)]
    if len(annotators) >= 2 and len(everyone) > 0:
        counts = _counts(labels, column, everyone)
        report["all_annotators"] = {
            "n_items": int(len(everyone)),
            "n_raters": len(annotators),
            "fleiss_kappa": fleiss_kappa(counts),
            "observed_agreement": float(np.mean(counts.max(axis=1) == len(annotators))),
        }
    two = per_item.index[per_item == 2]
    if len(two) > 0:
        counts = _counts(labels, column, two)
        report["two_annotators"] = {
            "n_items": int(len(two)),
            "fleiss_kappa": fleiss_kappa(counts),
            "observed_agreement": float(np.mean(counts.max(axis=1) == 2)),
        }
    pairs = {}
    wide = labels.pivot_table(index="item_id", columns="annotator", values=column,
                              aggfunc="last")
    for a, b in combinations(annotators, 2):
        both = wide[[a, b]].dropna()
        if len(both) > 0:
            pairs[f"{a}|{b}"] = {"n_items": int(len(both)),
                                 "cohen_kappa": cohen_kappa(both[a].astype(str),
                                                            both[b].astype(str))}
    report["pairwise"] = pairs
    return report
