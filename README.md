# SPOILERNets

```bash
python -m venv .venv
source .venv/bin/activate
```

Run `download.py` to down load the dataset


## P1: ingest and EDA

Needs `goodreads_reviews_spoiler.json.gz`, `goodreads_reviews_spoiler_raw.json.gz` and
`goodreads_books.json.gz` in `datasets/`.

```bash
pip install -r requirements.txt
python -m pytest tests
python scripts/p1_ingest.py --config configs/p1_ingest.yaml
python scripts/p1_stats.py --config configs/p1_ingest.yaml
```

Then run `notebooks/01_eda.ipynb`. Tables with review text go to `data/p1/` (never committed);
counts and rates go to `results/p1/`.

## P2: splits

```bash
python scripts/p2_splits.py --config configs/p2_splits.yaml
```

The split is frozen in `splits/` (IDs only, committed) and identified by the hash in
`splits/manifest.json`. The script never draws again while those files exist: it checks the hash
and the leakage rules, then rebuilds the sentence tables in `data/splits/` and `data/eval/`.
Never delete or regenerate `splits/` once training has started.

`data/splits/train_review_disjoint.parquet` holds tags from validation and test books. Use it only
for the TF-IDF memorization check, never for any other model, for DF-IIF or for reviewer tag rates.
In `splits/works.csv`, `series_in_train` marks works whose series also appears in the training works;
leaving them out gives the series-leakage robustness check without retraining.

### Audit books

Needs `goodreads_book_authors.json.gz` (UCSD) in `datasets/` and the CMU Book Summary Dataset copy
named in the config.

```bash
python scripts/p2_audit_books.py --config configs/p2_audit_books.yaml
```

`splits/audit_books.csv` is the frozen list; its hash is in `splits/audit_books_manifest.json`.
`data/summaries/plot_summaries.parquet` also covers validation works, for the audit pilots.
