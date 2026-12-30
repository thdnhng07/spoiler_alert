"""P4: fit the linear baselines and choose C on validation tags only.

Class imbalance is handled in the loss (class_weight="balanced"), as CLAUDE.md asks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from spoiler_shield.features.baselines import TOKEN_PATTERN


@dataclass
class Design:
    """Turns sentences into a feature matrix; everything is fitted on the training rows."""
    tfidf: dict | None = None             # TfidfVectorizer arguments, or None for no text
    dense: Sequence[str] = ()             # extra numeric columns, standardized
    vectorizer: TfidfVectorizer | None = field(default=None, init=False)
    scaler: StandardScaler | None = field(default=None, init=False)

    def fit(self, texts: list[str], extra: pd.DataFrame) -> "Design":
        if self.tfidf is not None:
            args = {**self.tfidf, "ngram_range": tuple(self.tfidf.get("ngram_range", (1, 1)))}
            self.vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, dtype=np.float32,
                                              **args).fit(texts)
        if self.dense:
            self.scaler = StandardScaler().fit(extra[list(self.dense)].to_numpy())
        return self

    def transform(self, texts: list[str], extra: pd.DataFrame) -> sp.csr_matrix:
        blocks = []
        if self.vectorizer is not None:
            blocks.append(self.vectorizer.transform(texts))
        if self.dense:
            blocks.append(sp.csr_matrix(self.scaler.transform(extra[list(self.dense)].to_numpy())))
        return sp.hstack(blocks, format="csr")

    @property
    def n_features(self) -> int:
        return (len(self.vectorizer.vocabulary_) if self.vectorizer is not None else 0) + len(self.dense)


def fit_and_select(x_train, y_train, x_val, y_val, grid: Sequence[float],
                   max_iter: int = 2000) -> tuple[LogisticRegression, pd.DataFrame]:
    """One model per C on the training rows; the best validation AP wins (ties: smaller C)."""
    rows, models = [], {}
    for c in sorted(grid):
        model = LogisticRegression(C=c, class_weight="balanced", solver="liblinear",
                                   max_iter=max_iter).fit(x_train, y_train)
        models[c] = model
        rows.append({"C": c, "validation_ap": average_precision_score(y_val, model.decision_function(x_val))})
    table = pd.DataFrame(rows)
    best = table.loc[table["validation_ap"].idxmax(), "C"]
    table["selected"] = table["C"] == best
    return models[best], table


def score_table(model: LogisticRegression, name: str, parts: dict[str, tuple]) -> pd.DataFrame:
    """docs/interfaces.md section 2: sentence_id, model, seed, split, score."""
    out = [pd.DataFrame({"sentence_id": ids.to_numpy(), "model": name, "seed": 0, "split": split,
                         "score": model.decision_function(x).astype(float)})
           for split, (ids, x) in parts.items()]
    return pd.concat(out, ignore_index=True)
