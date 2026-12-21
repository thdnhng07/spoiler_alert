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
