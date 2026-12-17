# Hand-off formats for P7 and P8 (proposal)

**Status:** proposal by Hieu, 2026-12-17, to agree with Trung and Thanh.

My code reads these formats today, and its tests use synthetic tables in exactly this shape. If you need something different, edit this file in a PR and I'll change my side to match. Paths are relative to the repo root.

## Where files live

| Kind | Where | In git? |
|---|---|---|
| Anything holding review or sentence text | `data/…` (gitignored) or Drive | never |
| IDs, labels, frames, manifests | `audit/…` | yes |
| Metrics tables and figures | `results/…` | yes |
| Large score files and checkpoints | `data/…` or Drive | no |

Tables can be Parquet, CSV or JSON Lines; the reader chooses by extension. ID columns (`sentence_id`, `item_id`, `review_id`, `work_id`, `book_id`, `user_id`, `annotator`, `model`) are always read as strings.

## 1. Evaluation sentence table: Trung (P2) + Thanh (P3 flags) → Hieu (P7)

`data/eval/sentences.parquet`: one row per validation or test-pool sentence.

| Column | Type | From | Notes |
|---|---|---|---|
| `sentence_id` | str | P1 | unique; the same ID everywhere in the pipeline |
| `split` | `validation` \| `test` | P2 | |
| `work_id` | str | P2 | the bootstrap resamples works |
| `tag` | 0/1 | P1 | the reviewer's tag |
| `n_chars` | int | P1 | sentence length, for "share of text hidden" |
| `position` | `first` \| `middle` \| `last` \| `only` | P3 | evaluation flag, never a model input |
| `tag_run` | `start` \| `inside` \| `untagged` | P3 | evaluation flag, never a model input |
| `split_hash` | str | P2 | the frozen split hash; P7 records it and checks it |

## 2. Score tables: Trung (P4), Thanh (P6) → Hieu (P7)

`data/scores/<model>.parquet` (any number of files, matched by a glob): one row per sentence × model × seed, covering **every** validation and test sentence.

| Column | Type | Notes |
|---|---|---|
| `sentence_id` | str | |
| `model` | str | IDs from section 7 |
| `seed` | int | 0 for deterministic baselines |
| `split` | `validation` \| `test` | must match the sentence table |
| `score` | float | higher = more likely a spoiler; any monotone scale is fine |

P7 stops with a clear message if a model or seed misses a sentence, if a split disagrees, or if a work appears in both splits. Thresholds are chosen on validation rows only.

## 3. Sampling frames and samples: Trung → Hieu (P8), everyone (P9)

`audit/frames/<sample>.csv`: IDs only. Never shown to annotators.

| Column | Notes |
|---|---|
| `sentence_id` | |
| `sample` | `pilot1`, `pilot2`, `mined`, `prevalence`, `pairwise_M1_vs_M4`, `pairwise_D1_vs_M0` |
| `stratum` | e.g. `tagged`, `g1` … `g4` |
| `N_h`, `n_h` | stratum population and sample size |
| `inclusion_prob` | n_h / N_h for simple random sampling within strata |

The batch builder (`scripts/p8_prepare_batch.py`) needs only `sentence_id` and, to balance each annotator's share within each sample, `sample`. The other columns are for P9.

## 4. ±2 annotation view: Thanh (P3) → Hieu (P8)

`data/p3/annotation_view.parquet`: test-pool sentences (and the pilot books), never truncated.

| Column | Notes |
|---|---|
| `sentence_id`, `work_id` | |
| `left2`, `left1`, `target`, `right1`, `right2` | empty string at a review boundary |

## 5. Book text: Trung (P1); plot summaries: owner to agree

| File | Columns |
|---|---|
| `data/p1/books.parquet` | `work_id`, `title`, `description` |
| `data/summaries/plot_summaries.parquet` | `work_id`, `plot_summary`, `summary_source` (`cmu` \| `wikipedia`) |

**Plot summaries have no owner in the plan yet.** They are needed for the audit books and for the pilot books.

## 6. Annotation outputs: Hieu (P8) → everyone (P9)

All of these hold IDs and labels only, and are committed.

- **`audit/items/<batch>_manifest.csv`**: `item_id`, `sentence_id`. Item IDs are opaque hashes; the page shows only these.
- **`audit/assignments/<batch>.csv`**: `item_id`, `annotator`, `role` (`all` \| `primary` \| `second`), `position`.
- **`audit/annotations/<batch>/<annotator>.csv`**: one file per annotator, append-only, latest row wins.
  - `item_id`, `annotator`, `spoiler` (0/1), `spoiler_type` (`explicit` \| `subtle` \| `context-dependent` \| `none`), `confidence` (1–3), `flag_unreadable` (0/1), `guideline_version`, `saved_utc`.
- **`audit/annotations/<batch>/adjudications.csv`**: same columns, written by the third annotator.
- **`audit/annotations/<batch>/disagreements.csv`**: `item_id`, `reason` (`spoiler` \| `type`).

The item text itself (`data/audit/<batch>_items.jsonl`) is gitignored.

## 7. LLM labels: Hieu → everyone (P9), Thanh (M6)

`audit/llm_labels/<batch>.csv`: `item_id`, `llm_spoiler`, `llm_type`, `llm_confidence`, `p_yes`, `parse_ok`, `model`, `prompt_version`.

For M6, the same script labels H from a blind item table built from training sentences. Its output goes under `data/`, keyed by an item manifest.

## 8. Model IDs (proposal)

Use these in score files and tables. The neural names follow the proposal (CLAUDE.md); the baseline IDs are new and need agreeing.

| ID | Model |
|---|---|
| `LR_struct` | Structural LR |
| `TFIDF_LR` | TF-IDF + LR |
| `TFIDF_LR_DFIIF` | TF-IDF + LR + DF-IIF |
| `TFIDF_LR_TAGRATE` | TF-IDF + LR + reviewer tag rate |
| `SBERT_LR` | Sentence-BERT + LR |
| `D1` | DistilBERT, sentence only |
| `M0` | DistilBERT, ±1 context (D2), weighted CE |
| `M1`, `M1_ctrl` | hard negative mining; its random control |
| `M2_25`, `M2_50`, `M2_100` | soft relabel of 25/50/100% of F |
| `M3` | clean, then mine |
| `M4_clow`, `M4_chat`, `M4_cplus` | nnPU at the audit lower bound, ĉ, c⁺ |
| `M5`, `M6`, `M7` | SAR-PU, LLM-filtered mining, VPU |
| `E1_M0`, `E1_M1`, `E1_M4` | DeBERTa-v3 runs |
| `B1_M0`, `B1_M4` | description cross-encoder runs |
| `C1`, `C1_nouser`, `C2` | SpoilerNet with/without user bias; hierarchical transformer |

**Open:** which M4 variant is "M4" in the pre-registered pair M1 vs M4.
