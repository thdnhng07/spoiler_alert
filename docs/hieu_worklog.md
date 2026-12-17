# Hieu's part: work done before other stages deliver (2026-12-17)

This covers everything in Hieu's stages (P7, P8, the LLM labels, the P10 demo) that does not need outputs from Trung or Thanh. Nothing here touches real data: all code is tested on synthetic or invented inputs. **It is committed on the `Hieu` branch, one commit per stage, and not pushed.**

## Overview

| Stage | What exists now | Status |
|---|---|---|
| P7 test scoring and tag metrics | metric code, book bootstrap, entry script, config | tested; waiting for score tables (P4, P6) and the sentence table (P2, P3) |
| P8 audit design | pre-registration draft, guideline v0, file formats | drafts for the team to review |
| P8 audit tooling | annotation page, batch builder, assignment, agreement, adjudication | tested; the page runs today with invented items |
| LLM labels | prompt, answer parser, P(yes), Colab runner, config | prompt and parser tested; the runner has not been run (needs a GPU) |
| P10 demo | Streamlit page with a placeholder scorer | runs; waiting for an M0 checkpoint (P6) |
| P10 simulation | nothing | blocked: the scripts are not in the repo yet (P0, Thanh) |

**Tests:** 85, all passing (`.venv\Scripts\python -m pytest tests`, about 5 seconds).

## 1. P7: tag-based metrics

**Files**
- [src/spoiler_shield/eval/metrics.py](../src/spoiler_shield/eval/metrics.py): AP, AP lift, precision/recall/F1 at a threshold, share of sentences and of text hidden at a recall target.
- [src/spoiler_shield/eval/tag_metrics.py](../src/spoiler_shield/eval/tag_metrics.py): the P7 engine.
- [scripts/p7_tag_metrics.py](../scripts/p7_tag_metrics.py): entry point.
- [configs/p7_metrics.yaml](../configs/p7_metrics.yaml): config.

**What the engine does**
- **Input checks.** It checks both tables and stops with a clear message if a model or seed misses a sentence, a split disagrees, or **a work appears in both validation and test** (leakage).
- **Thresholds.** It chooses each model's thresholds **on validation tags only**: max F1, and the highest threshold that reaches 90% recall. A test confirms that flipping every test tag leaves the thresholds unchanged.
- **Test metrics.** It scores the test pool with **bootstrap CIs that resample books** (`work_id`). Every model and seed shares the same resamples, so model differences are paired.
- **Outputs.** It reports per seed, per model (mean over seeds, SD, and a CI for the mean), and per pre-registered pair (difference with CI). It writes CSV tables plus a manifest (config, input hashes, split hash, git commit) to `results/p7/`.
- **Subsets.** It supports the subsets Thanh proposed for H4 in the Notion P3 section: middle sentences only, tagged-run starts, tagged-run insides.

**Speed.** On a synthetic test pool of 100k sentences on this laptop, one model × seed × subset takes about 4 s for 1,000 bootstrap resamples.

**Checks.** AP matches scikit-learn (with ties and weights) and a brute-force definition. A worked example matches a hand calculation.

## 2. P8: audit design documents

- **[audit/preregistration.md](../audit/preregistration.md)**: **DRAFT, not registered.** It holds:
  - hypotheses H1–H5;
  - sample sizes: pilots 60 + 60; mined 150; prevalence 40 tagged + 60/80/80/40; pairwise 2 × 150;
  - model pairs;
  - **seeds**;
  - blinding, estimation, and the rule that gaps below the stated power are reported as unresolved.

  Where I couldn't verify against the proposal (it isn't in the repo), I marked the spot **[CHECK]** instead of guessing. Team decisions are marked **[OPEN]**; section 11 lists all eight.
- **[audit/guideline.md](../audit/guideline.md)**: annotation guideline v0.
  - The rule: the publisher description is the line.
  - What is not a spoiler; the three types with a decision question; harder cases; the confidence scale; how to work.
  - Pilots and adjudication, and 12 worked examples on an **invented** book, so no corpus text is in git.
- **[audit/README.md](../audit/README.md)**: what goes in `audit/` (IDs and labels only) and how a batch runs.
- **[docs/interfaces.md](interfaces.md)**: the file formats I'm asking Trung and Thanh for, the formats I deliver, and proposed model IDs. It's a proposal; agree or edit it together.

**Seeds** are not picked by hand. Each one is the first 32 bits of SHA-256 of a public label (for example `spoiler-shield/audit/mined_sample` → 3504051433), so anyone can recompute them and nobody could have chosen them after seeing data ([seeds.py](../src/spoiler_shield/audit/seeds.py)). A test pins the values.

## 3. P8: audit tooling

**Files**
- [app/annotate.py](../app/annotate.py): the Streamlit annotation page.
- [src/spoiler_shield/audit/](../src/spoiler_shield/audit/): the modules below.
- [scripts/p8_prepare_batch.py](../scripts/p8_prepare_batch.py), [scripts/p8_agreement.py](../scripts/p8_agreement.py): entry points.
- [configs/annotation_mock.yaml](../configs/annotation_mock.yaml) runs now; [configs/annotation_pilot1.yaml](../configs/annotation_pilot1.yaml) is the template for when data arrives.

**Blinding** (`blinding.py`)
- The page and the LLM read items only through a check that accepts the visible columns and nothing else: title, description, summary, ±2 sentences, target.
- A `tag`, `stratum`, `model`, `score` or corpus-ID column stops the page with an error; it is not silently dropped.
- Item IDs must be opaque hashes, because a review ID could be looked up on Goodreads, where the tags are visible.

**Page** (`app/annotate.py`)
- Shows the description, summary and ±2 context, with the target highlighted and the start and end of the review marked.
- Asks for yes/no, type and confidence 1–3, and offers an "unreadable" flag.
- Has Previous/Next navigation; a changed answer is appended, and the latest answer counts.
- Saves **IDs and labels only**, one CSV per annotator, so you never get merge conflicts.
- Review text is HTML-escaped; there is a test for this.

**Batch building** (`items.py`, `assign.py`)
- Joins the sampled sentence IDs with the ±2 view, the descriptions and the summaries.
- Writes the text-bearing items under `data/` and an `item_id → sentence_id` manifest under `audit/`. It refuses to write items anywhere in the repo outside `data/`.
- Assignment:
  - "all" mode (pilots): everyone labels everything.
  - "split" mode (audit): a third each, balanced within each sample, with 20% double-labelled by a different person.
  - Each person gets their own shuffled order.

**Agreement and adjudication** (`agreement.py`, `annotations.py`)
- Fleiss' κ (the pilot gate) and Cohen's κ per pair.
- A disagreement list (IDs and reason only).
- Final labels: single, agreed or adjudicated. Adjudication must be done by the third person.
- Fleiss' κ reproduces the textbook example (0.210); Cohen's κ matches scikit-learn.

## 4. Zero-shot LLM labels (Qwen2.5-7B-Instruct)

**Files**
- [src/spoiler_shield/models/llm.py](../src/spoiler_shield/models/llm.py): prompt, parser and P(yes).
- [scripts/llm_label.py](../scripts/llm_label.py): Colab runner.
- [configs/llm_zero_shot.yaml](../configs/llm_zero_shot.yaml): config.

**Design**
- **Same view as annotators.** The model gets the same fields, through the same blinding check, and the instructions condense the guideline.
- **Review text is data.** It is fenced in tags, tag look-alikes inside reviews are neutralised, and the model is told to ignore instructions inside the tags. A test tries an injection.
- **P(yes).** It comes from the raw first-token logits of yes and no, for M6's soft labels.
- **The runner** is resumable (it appends after every batch), has a `--limit` flag for a timing run, and writes IDs and labels only.

**Not run.** It needs a GPU and a model download. Per CLAUDE.md, do a `--limit 50` timing run first and ask the team if the full run looks longer than about an hour.

## 5. P10 demo

- **Files:** [app/demo.py](../app/demo.py) and [src/spoiler_shield/demo.py](../src/spoiler_shield/demo.py).
- **What it does:** paste a review, see a score per sentence, and blur the highest-scoring ones up to a hiding budget.
- **Placeholder scorer.** It currently uses a keyword rule that the page labels **"not a trained model"**. Replace it with the M0 checkpoint after P6, building inputs with Thanh's P3 assembler, or the demo will score differently from training.
- **Splitter.** The sentence splitter is rough and won't match the corpus segmentation exactly; the page says so.

## 6. Other changes

- **`.gitignore`**: now also ignores `data/` (anything holding review text) and `.pytest_cache/`. P0 is Thanh's, so tell him; it's two lines.
- **`tests/conftest.py`** and a two-line `sys.path` shim in each script and app make `src/` importable. They can go once Thanh's P0 adds packaging.
- **The project `.venv`** got pytest, pyyaml, streamlit and scikit-learn (used only to cross-check tests). **I did not edit `requirements.txt`**, because P0 (Thanh) is splitting it into core and GPU extras.
- **Unchanged**: `docs/pipeline.md`, `download.py` and everything else.

## 7. Decisions I made that you should confirm

1. **Seeds** from SHA-256 of public labels (above).
2. **Threshold rule**: max F1 on validation; ties go to the highest threshold.
3. **"Share of text hidden at 90% recall"** is reported two ways: read off the test ranking (no selection involved), and at the threshold chosen on validation to reach 90% (with the recall it actually reaches on test). Pick one as the headline.
4. **AP lift** = AP ÷ tag rate (a ratio, not a difference).
5. **Bootstrap**: 1,000 resamples of works, percentile 95% CIs.
6. **Confidence** on a 1–3 scale, plus an "unreadable" flag that is not in the plan.
7. **Adjudication** by the third annotator, blind to who said what.
8. **Pilot sentences** from books outside the audit list, so no audit sentence is seen before registration.
9. **LLM quantization**: 4-bit by default, because fp16 doesn't fit a T4. It goes in the report.
10. **Guideline v0 edge-case rules**: series, tips vs guesses, reactions to the ending. Revisit them after pilot 1.

## 8. What I could not do yet

| Task | Blocked by |
|---|---|
| Pairwise sampler (2 × 150) | pre-registration decisions (design, sides, seed) and the P7 score table |
| Simulation re-run (P10) | the simulation scripts are not in the repo (P0, Thanh); the audited values come from P9 |
| Pilots | the P1 sentence table, the P3 ±2 view, and plot summaries for the pilot books |
| Any real P7 run | P2/P3 sentence table, P4/P6 scores |
| LLM run | a GPU, and the team's OK if it runs over about an hour |
| Filling the [CHECK] items | the proposal file (not in the repo) |

## 9. What to send teammates

- **Thanh (P0)**:
  - add `pyyaml`, `streamlit` and `pytest` (core) and `scikit-learn` (tests) to the requirements;
  - on Colab, `torch`, `transformers` (a recent version: the runner uses `output_logits`), `accelerate` and `bitsandbytes`;
  - make CI run `tests/`;
  - copy the simulation scripts into `simulation/`;
  - note the `.gitignore` change.
- **Thanh (P3)**: the ±2 annotation view and the `position`/`tag_run` flags in the formats of `docs/interfaces.md` §1 and §4.
- **Trung**:
  - the evaluation sentence table (§1), the frames (§3) and the book table (§5);
  - please check the ĝ-strata questions in the pre-registration.
- **Everyone**:
  - decide who fetches the plot summaries;
  - review the pre-registration's [OPEN] list.

## 10. Try it

```bash
.venv\Scripts\python -m pytest tests                                   # 85 tests
.venv\Scripts\streamlit run app/annotate.py -- --config configs/annotation_mock.yaml
.venv\Scripts\streamlit run app/demo.py
```

Mock answers go to `data/mock_annotations/`, which is gitignored and never reaches `audit/`.
