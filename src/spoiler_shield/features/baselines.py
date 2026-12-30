"""P4: features of the linear baselines, fitted on training data only.

Text goes through P3's `clean_spacing` first: the spacing left where a spoiler marker was cut out
gives the label away (docs/p3-context-windows.md, section 4).

- structural: layout and surface cues (position, length, capitals, punctuation).
- DF-IIF (SpoilerNet): for word w in a review of book i, DF(w, i) = share of i's reviews that
  contain w, and IIF(w) = log((|I| + 1) / (|I_w| + 1)) over all books. Both are counted on review
  text alone, with no tag, so they may use the reviews of unseen books (CLAUDE.md).
- reviewer tag rate: Beta-binomial smoothed share of a user's sentences that are tagged, counted
  over the reviews of training works only. Unseen users get the prior mean.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import betaln, logit
from sklearn.feature_extraction.text import CountVectorizer

from spoiler_shield.data.spacing import clean_spacing

TOKEN_PATTERN = r"(?u)\b\w+\b"  # keeps one-letter words such as "I"

STRUCTURAL = ["rel_position", "sentence_index_log", "n_sentences_log", "first", "last", "only",
              "n_chars_log", "n_words_log", "upper_share", "digit_share", "exclamations",
              "questions", "ellipses", "quotes", "parentheses", "all_caps_words"]


def clean_texts(texts: Iterable[str]) -> list[str]:
    return [clean_spacing(t) for t in texts]


def structural_features(df: pd.DataFrame, texts: list[str]) -> pd.DataFrame:
    """One row per sentence. `texts` must already be cleaned."""
    s = pd.Series(texts, index=df.index)
    letters = s.str.count(r"[^\W\d_]").clip(lower=1)
    chars = s.str.len().clip(lower=1)
    out = pd.DataFrame({
        "rel_position": df["rel_position"].astype(float),
        "sentence_index_log": np.log1p(df["sentence_index"]),
        "n_sentences_log": np.log1p(df["n_sentences"]),
        "first": (df["sentence_index"] == 0).astype(float),
        "last": (df["sentence_index"] == df["n_sentences"] - 1).astype(float),
        "only": (df["n_sentences"] == 1).astype(float),
        "n_chars_log": np.log1p(s.str.len()),
        "n_words_log": np.log1p(s.str.split().str.len()),
        "upper_share": s.str.count(r"[A-Z]") / letters,
        "digit_share": s.str.count(r"\d") / chars,
        "exclamations": s.str.count("!"),
        "questions": s.str.count(r"\?"),
        "ellipses": s.str.count(r"\.\.\.|\u2026"),
        "quotes": s.str.count("[\"\u201c\u201d]"),
        "parentheses": s.str.count(r"\("),
        "all_caps_words": s.str.count(r"\b[A-Z]{2,}\b"),
    })
    return out[STRUCTURAL].astype(float)


# ---------------------------------------------------------------- DF-IIF

def dfiif_vocabulary(train_texts: list[str], min_df: int) -> CountVectorizer:
    """Binary unigram vocabulary, fitted on training sentences."""
    return CountVectorizer(token_pattern=TOKEN_PATTERN, binary=True, min_df=min_df,
                           dtype=np.int32).fit(train_texts)


class DfIifCounter:
    """Streams every review once and keeps only what the features need.

    `needed` marks the (work, word) pairs that occur in a sampled sentence: only their review
    counts are kept. Which works contain each word is kept as a bit array for IIF.
    """

    def __init__(self, vocab: CountVectorizer, works: list[str], needed: sp.csr_matrix):
        self.vocab, self.works = vocab, works
        self.row = {w: i for i, w in enumerate(works)}
        n_words = len(vocab.vocabulary_)
        self.needed = needed.astype(bool).tocsr()
        self.counts = sp.csr_matrix((len(works), n_words), dtype=np.int64)
        self.n_reviews = np.zeros(len(works), dtype=np.int64)
        self.bits = np.zeros((len(works), (n_words + 7) // 8), dtype=np.uint8)
        self._pending: pd.DataFrame | None = None

    def add(self, chunk: pd.DataFrame, last: bool = False) -> None:
        """chunk: review_id, work_id, text, in file order (sentences of a review are adjacent)."""
        if self._pending is not None:
            chunk = pd.concat([self._pending, chunk], ignore_index=True)
        self._pending = None
        if not last and len(chunk):  # the last review may continue in the next chunk
            tail = chunk["review_id"] == chunk["review_id"].iloc[-1]
            self._pending, chunk = chunk[tail], chunk[~tail]
        if not len(chunk):
            return
        x = self.vocab.transform(chunk["text"].tolist())
        review, first = pd.factorize(chunk["review_id"])[0], ~chunk["review_id"].duplicated()
        n_rev = review.max() + 1
        to_review = sp.csr_matrix((np.ones(len(chunk)), (review, np.arange(len(chunk)))),
                                  shape=(n_rev, len(chunk)))
        present = (to_review @ x).tocsr()
        present.data[:] = 1
        work_of_review = chunk.loc[first.to_numpy(), "work_id"].map(self.row).to_numpy()
        if np.isnan(work_of_review.astype(float)).any():
            raise ValueError("a review belongs to a work outside the list")
        np.add.at(self.n_reviews, work_of_review, 1)
        to_work = sp.csr_matrix((np.ones(n_rev), (work_of_review, np.arange(n_rev))),
                                shape=(len(self.works), n_rev))
        by_work = (to_work @ present).tocoo()
        np.bitwise_or.at(self.bits, (by_work.row, by_work.col // 8),
                         (128 >> (by_work.col % 8)).astype(np.uint8))
        self.counts = self.counts + by_work.tocsr().multiply(self.needed).astype(np.int64)

    def finish(self) -> tuple[sp.csr_matrix, np.ndarray]:
        """DF(w, i) for the needed pairs (works x words), and IIF(w)."""
        if self._pending is not None:
            self.add(self._pending.iloc[:0], last=True)  # flush
        n_with = np.unpackbits(self.bits, axis=1)[:, : self.counts.shape[1]].sum(axis=0)
        iif = np.log((len(self.works) + 1) / (n_with + 1))
        df = sp.diags(1 / np.maximum(self.n_reviews, 1)) @ self.counts
        return df.tocsr(), iif


def needed_pairs(vocab: CountVectorizer, works: list[str], sentence_work: pd.Series,
                 texts: list[str]) -> sp.csr_matrix:
    """Works x words: True where a sampled sentence of that work contains the word."""
    row = {w: i for i, w in enumerate(works)}
    x = vocab.transform(texts)
    rows = sentence_work.map(row).to_numpy()
    to_work = sp.csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))),
                            shape=(len(works), len(rows)))
    out = (to_work @ x).tocsr()
    out.data[:] = 1
    return out


def dfiif_features(vocab: CountVectorizer, df: sp.csr_matrix, iif: np.ndarray, works: list[str],
                   sentence_work: pd.Series, texts: list[str]) -> pd.DataFrame:
    """Per sentence: max and mean DF-IIF over its distinct vocabulary words (0 if it has none)."""
    row = {w: i for i, w in enumerate(works)}
    x = vocab.transform(texts).tocsr().astype(float)
    weights = df[sentence_work.map(row).to_numpy()].multiply(x).multiply(iif[None, :]).tocsr()
    n = np.diff(x.indptr)
    top = weights.max(axis=1).toarray().ravel()
    mean = np.asarray(weights.sum(axis=1)).ravel() / np.maximum(n, 1)
    return pd.DataFrame({"dfiif_max": top, "dfiif_mean": mean}, index=sentence_work.index)


# ---------------------------------------------------------------- reviewer tag rate

def fit_beta_prior(tagged: np.ndarray, total: np.ndarray) -> tuple[float, float]:
    """Beta(a, b) prior on users' tag rates by Beta-binomial maximum likelihood."""
    def nll(params: np.ndarray) -> float:
        a, b = np.exp(params)
        return -(betaln(tagged + a, total - tagged + b) - betaln(a, b)).sum()

    mean = tagged.sum() / total.sum()
    start = np.log([mean * 10, (1 - mean) * 10])
    a, b = np.exp(minimize(nll, start, method="Nelder-Mead").x)
    return float(a), float(b)


class ReviewerRate:
    """Smoothed tag rate per user, from (user_id, review_id, n_sentences, n_tagged) of training
    reviews. A training sentence leaves its own review out, so its feature never contains its tag.
    """

    def __init__(self, reviews: pd.DataFrame):
        self.reviews = reviews.set_index("review_id")[["user_id", "n_sentences", "n_tagged"]]
        users = self.reviews.groupby("user_id")[["n_sentences", "n_tagged"]].sum()
        self.users = users
        self.a, self.b = fit_beta_prior(users["n_tagged"].to_numpy(), users["n_sentences"].to_numpy())

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        """df: user_id, review_id. Returns logit of the smoothed rate and log of the evidence."""
        u = self.users.reindex(df["user_id"].to_numpy()).fillna(0).to_numpy()
        own = self.reviews.reindex(df["review_id"].to_numpy())
        same_user = (own["user_id"].to_numpy() == df["user_id"].to_numpy())
        own = own[["n_sentences", "n_tagged"]].fillna(0).to_numpy() * same_user[:, None]
        total, tagged = (u - own).T
        rate = (tagged + self.a) / (total + self.a + self.b)
        return pd.DataFrame({"user_rate_logit": logit(rate), "user_sentences_log": np.log1p(total)},
                            index=df.index)

    @property
    def prior_mean(self) -> float:
        return self.a / (self.a + self.b)

