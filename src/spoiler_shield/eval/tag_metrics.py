"""P7: tag-based evaluation of every model and seed on the test pool.

Inputs (formats proposed in docs/interfaces.md):
  sentences  one row per validation or test sentence:
             sentence_id, split ('validation' | 'test'), work_id, tag (0/1),
             optional n_chars (text length), position and tag_run (P3 evaluation flags)
  scores     long table, one row per sentence x model x seed:
             sentence_id, model, seed, split, score (higher = more likely a spoiler)

Leakage rules enforced here (CLAUDE.md):
  * each model's thresholds are chosen on validation tags only, then frozen and applied to test;
  * no work may appear in both validation and test;
  * nothing here reads audit labels.

Confidence intervals come from a book-level bootstrap: draw as many works as the test pool has,
with replacement, and weight each sentence by how often its work was drawn. Sentences of one book
are correlated, so resampling sentences would make the intervals too narrow. Every model and
seed is evaluated on the same resamples, so differences between models are paired.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .metrics import Curve, Ranking

SPLITS = ("validation", "test")
SENTENCE_COLUMNS = ("sentence_id", "split", "work_id", "tag")
SCORE_COLUMNS = ("sentence_id", "model", "seed", "split", "score")

METRICS = (
    "ap",                              # average precision on test tags
    "ap_lift",                         # AP / test tag rate
    "precision", "recall", "f1",       # at each model's max-F1 threshold, chosen on validation
    "hidden_share_sentences",          # share of sentences hidden to reach the recall target,
    "hidden_share_text",               #   and share of text (n_chars), read off the test ranking
    "valthr_recall",                   # recall on test at the recall-target threshold chosen
    "valthr_hidden_share_sentences",   #   on validation, and the shares it hides
    "valthr_hidden_share_text",
)


class InputError(ValueError):
    """The input tables are malformed or incomplete."""


class LeakageError(InputError):
    """The inputs break a leakage rule."""


@dataclass(frozen=True)
class Subset:
    """A slice of the test pool.

    rows       keep rows whose column value is listed, e.g. {"position": ["middle"]}
    positives  among tagged rows keep only matching ones; untagged rows are all kept,
               e.g. {"tag_run": ["start"]} = every negative plus the tagged run starts
    """

    name: str
    rows: Mapping[str, Sequence] = field(default_factory=dict)
    positives: Mapping[str, Sequence] = field(default_factory=dict)

    def mask(self, df: pd.DataFrame) -> np.ndarray:
        for col in [*self.rows, *self.positives]:
            if col not in df.columns:
                raise InputError(f"subset {self.name!r} needs column {col!r} in the sentence "
                                 "table (a P3 evaluation flag)")
        keep = np.ones(len(df), dtype=bool)
        for col, values in self.rows.items():
            keep &= df[col].isin(list(values)).to_numpy()
        if self.positives:
            pos_ok = np.ones(len(df), dtype=bool)
            for col, values in self.positives.items():
                pos_ok &= df[col].isin(list(values)).to_numpy()
            keep &= (df["tag"].to_numpy() == 0) | pos_ok
        return keep

    @classmethod
    def from_config(cls, spec: Mapping) -> "Subset":
        return cls(name=str(spec["name"]), rows=dict(spec.get("rows") or {}),
                   positives=dict(spec.get("positives") or {}))


ALL = Subset("all")


@dataclass
class EvalResult:
    counts: pd.DataFrame       # subset, n_sentences, n_tagged, n_works, tag_rate
    thresholds: pd.DataFrame   # model, seed, thresholds chosen on validation
    by_seed: pd.DataFrame      # subset, model, seed, metric, value, ci_low, ci_high
    by_model: pd.DataFrame     # subset, model, n_seeds, metric, mean, sd, min, max, ci_low, ci_high
    pairs: pd.DataFrame        # subset, model_a, model_b, metric, diff, ci_low, ci_high


def validate_inputs(sentences: pd.DataFrame, scores: pd.DataFrame) -> None:
    """Raise InputError or LeakageError unless both tables are complete and consistent."""
    missing = [c for c in SENTENCE_COLUMNS if c not in sentences.columns]
    if missing:
        raise InputError(f"sentence table lacks columns {missing}")
    missing = [c for c in SCORE_COLUMNS if c not in scores.columns]
    if missing:
        raise InputError(f"score table lacks columns {missing}")

    if sentences["sentence_id"].duplicated().any():
        raise InputError("sentence table has duplicate sentence_id values")
    bad_split = set(sentences["split"].unique()) - set(SPLITS)
    if bad_split:
        raise InputError(f"sentence table has unknown splits {sorted(bad_split)}; "
                         f"expected only {SPLITS}")
    if not sentences["tag"].isin([0, 1]).all():
        raise InputError("tag must be 0 or 1")

    works = sentences.groupby("split")["work_id"].agg(set)
    if len(works) == 2:
        shared = works["validation"] & works["test"]
        if shared:
            raise LeakageError(f"{len(shared)} works appear in both validation and test, "
                               f"e.g. {sorted(shared)[:5]}; the split must group by work_id")

    if scores.duplicated(["sentence_id", "model", "seed"]).any():
        raise InputError("score table has duplicate (sentence_id, model, seed) rows")
    if not np.isfinite(scores["score"].to_numpy(dtype=float)).all():
        raise InputError("score table has non-finite scores")
    split_of = sentences.set_index("sentence_id")["split"]
    known = scores["sentence_id"].isin(split_of.index)
    if not known.all():
        raise InputError(f"{int((~known).sum())} score rows refer to sentences missing from the "
                         "sentence table")
    mismatch = scores["split"].to_numpy() != split_of.reindex(scores["sentence_id"]).to_numpy()
    if mismatch.any():
        raise InputError(f"{int(mismatch.sum())} score rows disagree with the sentence table "
                         "about the split")

    expected = sentences["split"].value_counts()
    got = scores.groupby(["model", "seed", "split"]).size().unstack("split", fill_value=0)
    got = got.reindex(columns=list(SPLITS), fill_value=0)
    problems = []
    for (model, seed), row in got.iterrows():
        for split in SPLITS:
            if row[split] != expected.get(split, 0):
                problems.append(f"{model} seed {seed}: {row[split]} of "
                                f"{expected.get(split, 0)} {split} sentences scored")
    if problems:
        raise InputError("every model and seed must score every validation and test sentence: "
                         + "; ".join(problems[:10]))


def select_thresholds(sentences: pd.DataFrame, scores: pd.DataFrame,
                      recall_target: float) -> pd.DataFrame:
    """Each model and seed's thresholds, chosen on validation tags only."""
    val = sentences.loc[sentences["split"] == "validation", ["sentence_id", "tag"]]
    if val.empty or val["tag"].sum() == 0:
        raise InputError("validation needs at least one tagged sentence to choose thresholds")
    val_scores = scores[scores["split"] == "validation"].merge(val, on="sentence_id",
                                                              validate="many_to_one")
    rows = []
    for (model, seed), g in val_scores.groupby(["model", "seed"], sort=True):
        curve = Ranking.from_scores(g["tag"].to_numpy(), g["score"].to_numpy()).curve()
        best = curve.max_f1()
        at_target = curve.at_recall(recall_target)
        rows.append({
            "model": model, "seed": seed,
            "threshold_max_f1": best["threshold"], "val_f1": best["f1"],
            "val_precision": best["precision"], "val_recall": best["recall"],
            "threshold_recall_target": at_target["threshold"],
            "val_recall_at_target_threshold": at_target["recall"],
        })
    return pd.DataFrame(rows)


def _metric_vector(curve: Curve, thr_f1: float, thr_recall: float,
                   recall_target: float) -> np.ndarray:
    at_f1 = curve.at_threshold(thr_f1)
    at_target = curve.at_recall(recall_target)
    at_valthr = curve.at_threshold(thr_recall)
    ap = curve.average_precision()
    base = curve.base_rate
    lift = ap / base if base > 0 else float("nan")  # a resample can hold no tagged sentence
    return np.array([
        ap, lift,
        at_f1["precision"], at_f1["recall"], at_f1["f1"],
        at_target["hidden_share_sentences"], at_target["hidden_share_text"],
        at_valthr["recall"], at_valthr["hidden_share_sentences"],
        at_valthr["hidden_share_text"],
    ])


def _ci(samples: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval along axis 0, ignoring resamples where a metric is undefined."""
    alpha = (1.0 - level) / 2.0
    with np.errstate(all="ignore"):
        lo = np.nanpercentile(samples, 100 * alpha, axis=0)
        hi = np.nanpercentile(samples, 100 * (1 - alpha), axis=0)
    return lo, hi


def evaluate(sentences: pd.DataFrame, scores: pd.DataFrame, *, recall_target: float = 0.9,
             subsets: Iterable[Subset] = (ALL,), pairs: Iterable[Sequence[str]] = (),
             n_resamples: int = 1000, seed: int, ci_level: float = 0.95,
             group_col: str = "work_id", progress: bool = False) -> EvalResult:
    """Tag metrics with book-bootstrap CIs, per seed, per model (seed mean) and per pair."""
    validate_inputs(sentences, scores)
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    thresholds = select_thresholds(sentences, scores, recall_target)
    thr = {(r.model, r.seed): (r.threshold_max_f1, r.threshold_recall_target)
           for r in thresholds.itertuples(index=False)}

    test = sentences[sentences["split"] == "test"].reset_index(drop=True)
    wide = (scores[scores["split"] == "test"]
            .pivot(index="sentence_id", columns=["model", "seed"], values="score")
            .reindex(test["sentence_id"]))
    keys = sorted(wide.columns.tolist())
    codes, works = pd.factorize(test[group_col])
    y = test["tag"].to_numpy()
    lengths = test["n_chars"].to_numpy(dtype=float) if "n_chars" in test.columns else None

    subsets = list(subsets)
    names = [s.name for s in subsets]
    if len(set(names)) != len(names):
        raise InputError(f"subset names must be unique: {names}")
    prepared, count_rows = [], []
    for sub in subsets:
        m = sub.mask(test)
        n_pos = int(y[m].sum())
        count_rows.append({"subset": sub.name, "n_sentences": int(m.sum()), "n_tagged": n_pos,
                           "n_works": int(pd.unique(codes[m]).size),
                           "tag_rate": n_pos / m.sum() if m.sum() else float("nan")})
        if n_pos == 0:
            continue  # every metric is undefined; the counts table shows why
        rankings = {key: Ranking.from_scores(y[m], wide[key].to_numpy()[m],
                                             None if lengths is None else lengths[m])
                    for key in keys}
        prepared.append((sub.name, m, rankings))

    n_metrics = len(METRICS)
    point = {(name, key): _metric_vector(r.curve(), *thr[key], recall_target)
             for name, _, rankings in prepared for key, r in rankings.items()}
    boot = {k: np.empty((n_resamples, n_metrics)) for k in point}

    rng = np.random.default_rng(seed)
    n_works = len(works)
    resamples = range(n_resamples)
    if progress:
        from tqdm.auto import tqdm
        resamples = tqdm(resamples, desc="book bootstrap")
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in resamples:
            drawn = np.bincount(rng.integers(0, n_works, size=n_works), minlength=n_works)
            w_all = drawn[codes].astype(float)
            for name, m, rankings in prepared:
                w = w_all[m]
                for key, r in rankings.items():
                    boot[(name, key)][b] = _metric_vector(r.curve(w), *thr[key], recall_target)

    # Per seed.
    seed_rows = []
    for (name, (model, s)), values in point.items():
        lo, hi = _ci(boot[(name, (model, s))], ci_level)
        for i, metric in enumerate(METRICS):
            seed_rows.append({"subset": name, "model": model, "seed": s, "metric": metric,
                              "value": values[i], "ci_low": lo[i], "ci_high": hi[i]})

    # Per model: mean over its seeds; the CI is for that mean, on the shared resamples.
    model_seeds: dict[str, list] = {}
    for model, s in keys:
        model_seeds.setdefault(model, []).append(s)
    model_point, model_boot, model_rows = {}, {}, []
    for name, _, _ in prepared:
        for model, seed_list in model_seeds.items():
            stacked = np.stack([point[(name, (model, s))] for s in seed_list])
            mean = stacked.mean(axis=0)
            sd = stacked.std(axis=0, ddof=1) if len(seed_list) > 1 else np.full(n_metrics, np.nan)
            bmean = np.mean([boot[(name, (model, s))] for s in seed_list], axis=0)
            model_point[(name, model)], model_boot[(name, model)] = mean, bmean
            lo, hi = _ci(bmean, ci_level)
            for i, metric in enumerate(METRICS):
                model_rows.append({"subset": name, "model": model, "n_seeds": len(seed_list),
                                   "metric": metric, "mean": mean[i], "sd": sd[i],
                                   "min": stacked[:, i].min(), "max": stacked[:, i].max(),
                                   "ci_low": lo[i], "ci_high": hi[i]})

    # Pairs: difference of seed means, CI from the paired resamples.
    pair_rows = []
    for pair in pairs:
        a, b = (str(x) for x in pair)
        for model in (a, b):
            if model not in model_seeds:
                raise InputError(f"pair {a} vs {b}: no scores for model {model!r}")
        for name, _, _ in prepared:
            diff = model_point[(name, a)] - model_point[(name, b)]
            lo, hi = _ci(model_boot[(name, a)] - model_boot[(name, b)], ci_level)
            for i, metric in enumerate(METRICS):
                pair_rows.append({"subset": name, "model_a": a, "model_b": b, "metric": metric,
                                  "diff": diff[i], "ci_low": lo[i], "ci_high": hi[i]})

    return EvalResult(
        counts=pd.DataFrame(count_rows),
        thresholds=thresholds,
        by_seed=pd.DataFrame(seed_rows),
        by_model=pd.DataFrame(model_rows),
        pairs=pd.DataFrame(pair_rows, columns=["subset", "model_a", "model_b", "metric", "diff",
                                               "ci_low", "ci_high"]),
    )
