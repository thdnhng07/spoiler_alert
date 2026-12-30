# SPOILERNets

```bash
python -m venv .venv
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
python -m pytest tests
python download.py
```

`download.py` fetches the raw files listed in `configs/p0_download.yaml` (3.4 GB) and checks each one's
SHA-256. Files you already have are checked, not downloaded again.

Commit your code before a run whose results you will commit: each manifest records the git commit, and
adds `-dirty` when `src/`, `scripts/` or `configs/` had uncommitted changes. The first P1 and P2 manifests
were written before their code was committed; that code is in `347a80d` (P1) and `28f3af3` (P2).


## P1: ingest and EDA

Needs `goodreads_reviews_spoiler.json.gz`, `goodreads_reviews_spoiler_raw.json.gz` and
`goodreads_books.json.gz` in `datasets/`.

```bash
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

Needs `goodreads_book_authors.json.gz` (UCSD) and a copy of the CMU Book Summary Dataset; `download.py`
fetches both.

```bash
python scripts/p2_audit_books.py --config configs/p2_audit_books.yaml
```

`splits/audit_books.csv` is the frozen list; its hash is in `splits/audit_books_manifest.json`.
`data/summaries/plot_summaries.parquet` also covers validation works, for the audit pilots.

## P3: context windows

```bash
python scripts/p3_context.py --config configs/p3_context.yaml
```

Run it after `p2_splits.py`, and again whenever P2 is rerun: P2 rewrites `data/eval/sentences.parquet`
without the `position` and `tag_run` flags that P3 adds. The first run downloads three tokenizers
(about 5 MB, no model weights).

The context tables and the ±2 annotation view go to `data/p3/` (never committed); the truncation
report and the manifest go to `results/p3/`. P6 builds every model input with `assemble` in
`src/spoiler_shield/data/context.py` (`context=False` for D1). The specification is
`docs/p3-context-windows.md`.

## P4: feature baselines

```bash
python scripts/p4_dfiif.py --config configs/p4_baselines.yaml       # once; streams every review
python scripts/p4_embed.py --config configs/p4_baselines.yaml       # once; SBERT vectors, ~100 min on CPU, resumable
python scripts/p4_baselines.py --config configs/p4_baselines.yaml
```

Writes one score file per model to `data/scores/` (docs/interfaces.md section 2) and the validation
results to `results/p4/`. C is chosen on validation tags; test tags are dropped on loading and never
read. All text goes through P3's `clean_spacing` first. `TFIDF_LR_RD` is the review-disjoint run.
`SBERT_LR` uses all-MiniLM-L6-v2 (pinned revision in the config); its vectors in `data/p4/sbert/` are
reused by P5. `--models NAME` runs one model and writes `results/p4/*_NAME.*` instead.

## P5: cross-fitted ĝ, H, random control, F

```bash
python scripts/p5_ghat.py --config configs/p5_ghat.yaml   # after p4_embed.py; about 2 minutes
```

ĝ is SBERT + LR fitted **without** class weights, so that it stays on the probability scale, with C
chosen on validation log loss. On training sentences ĝ is out-of-fold (5-fold GroupKFold by work).
H is the top 2% of untagged training sentences by ĝ, the random control is the same number of random
untagged sentences, and F is the untagged sentences above the mean ĝ of tagged ones (which is also
the provisional ĉ). ĝ fitted on all of train scores the validation and test sentences, and the audit
books' test sentences form the frame for the mined and prevalence samples. No audit sample is drawn
here: that waits for the registered pre-registration. Outputs: ĝ and the sets in `data/p5/`
(not in git), numbers in `results/p5/`.
