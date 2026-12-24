# P3 Context windows: detailed plan

Owner: Thanh. This file expands the P3 row of [pipeline.md](pipeline.md). It is the plan only, with no code.

P3 sets the single input format for every context model (D2 with M0 to M7, E1) and for the sentence-only control D1. The H4 contrast, whether context helps more on the audit than on the tags, depends on these choices, so they are fixed here before any P6 run. Sections 1 to 9 are the specification; section 10 is the build plan. Checked on 23 December 2026 against P1 and P2's frozen splits; the numbers below come from those splits.

Agreed scope: a target too long for the budget makes its input grow until the whole target fits. The builder also produces the ±2 annotation view for the annotation page and the evaluation flags for P7. The B1 description slot and the demo are outside P3.

## What the data says

Measured on P2's train, validation and test samples together (split hash `3aa788356124…`): 30,419 reviews, 400,014 sentences, 3.09% tagged. Lengths are in whitespace words unless a row says tokens. The three tokenizers give 1.23 to 1.26 tokens per word.

| Measure | Value | Consequence |
|---|---|---|
| Sentence length: median / p99 / max | 13 / 49 / 147 words | A target almost never fills the 124-token content budget |
| Targets over 124 tokens (DistilBERT) | 8 of 400,014; the longest is 186 tokens | The grow-to-fit rule touches a handful of inputs |
| ±1 window: median / p95 / p99 | 41 / 84 / 108 words | 128 tokens is enough for most windows |
| Windows losing neighbour text at 128 tokens (DistilBERT) | train 1.6%, validation 1.8%, test 1.7% | Far below the 10% trigger (§3) |
| The same, tagged vs untagged | 2.5% vs 1.7% | Truncation hits tagged windows more often, so it is reported by tag |
| Mean length, tagged vs untagged | 16.1 vs 15.1 words | The reason for the gap above |
| Single-sentence reviews | 7.0% of reviews (median review: 8 sentences) | Context adds nothing for these |
| P(tagged ∣ previous sentence tagged) | 0.83 (0.007 if the previous one is untagged) | Tags come in runs (see §6) |
| "spoiler" in a neighbour, tagged vs untagged | 1.58% vs 0.77% | Reviewer warnings are a cue about tagging habits |
| Exact site markup left in the text | none | P1's stripping worked (see §4) |
| Odd spacing left where a marker was removed | 3,039 sentences, 29.6% of them tagged | Label leakage (see §4) |
| Incomplete reviews; empty sentences | none; none | An empty neighbour always means the edge of a review |

## Overview

```mermaid
flowchart LR
    ST["P1 sentence table (full reviews)"] --> NB["Neighbour lookup: same review, original sentence index"]
    SP["P2 frozen split tables"] --> NB
    NB --> CL["Shared spacing clean-up"]
    CL --> CT["Context table per split: left, target, right"]
    CL --> AV["Annotation view: ±2, never truncated (validation and test)"]
    NB --> EF["Evaluation flags: position, tag_run"]
    CT --> AS["Assembler per tokenizer: template + 128-token rule"]
    AS --> D1["D1: same template, neighbours blanked"]
    AS --> D2["D2, E1: ±1 context, M0 to M7"]
    CT --> RP["Truncation and context report + manifest hash"]
    AV --> ANN["Annotation page (P8)"]
    EF --> TM["Tag metrics (P7)"]

    classDef thanh fill:#fef3c7,stroke:#b45309,color:#0f172a
    classDef trung fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef hieu fill:#dcfce7,stroke:#15803d,color:#0f172a
    class NB,CL,CT,AS,D1,D2,RP,AV,EF thanh
    class ST,SP trung
    class ANN,TM hieu
```

## 1. Which sentences are neighbours

- Every sentence in the train, validation and test tables gets exactly one window.
- **The review-disjoint split gets no windows.** It holds tags from validation and test books, and P2 reserves it for the TF-IDF memorization check. The build never opens that file, so no neural model can be trained on it by mistake.
- The neighbours are the sentences directly before and after in the same review, found by the original sentence index in the P1 table. They are never taken from the split table's row order. Any filtering or de-duplication in P2 therefore leaves a sentence's neighbours unchanged. P2 samples whole reviews, and all 30,419 are complete, so the build takes the neighbours from P2's tables by that index and stops if any review is incomplete. A separate check against the full P1 table found no difference in any window.
- Adjacency is literal: a short sentence such as "Wow." is never skipped. A window then means the same thing everywhere, the annotation view included.
- A window never crosses a review boundary. At the start or end of a review, the missing neighbour is an empty string, not a placeholder word. The annotation page and the LLM prompt read an empty neighbour as the start or end of the review, so the build stops if any real sentence is empty.

## 2. Input template

- The input keeps reading order: classifier token, left neighbour, separator, target, separator, right neighbour, separator. Each encoder uses its own classifier and separator tokens (DistilBERT, DeBERTa-v3, ModernBERT). The target is always the second segment, even when the left neighbour is empty, so the model can always tell which segment is the target.
- **Why separators:** DistilBERT has no segment (token-type) embeddings, and DeBERTa-v3 and ModernBERT have none either. Separators are the one target marker that works the same way in all three. New marker tokens would start untrained and add a difference between encoders.
- **Why reading order:** a context-dependent spoiler ("then he dies") is resolved by reading left to right, and the encoders were pretrained on text in that order.
- **D1 (sentence only):** the same template with both neighbours left empty. D1 and D2 then differ only in the neighbour text, which keeps the H4 contrast clean.
- The assembler also returns which tokens belong to the target. P6 can then pool over the target tokens or use the classifier token; choosing the classifier head stays a P6 decision.

## 3. The 128-token budget

- The four special tokens leave a content budget of 124 tokens.
- The target goes in whole first. The neighbours split what remains equally, and a short neighbour hands its unused share to the other one.
- Each neighbour is cut at its far end: the left neighbour loses its beginning and the right neighbour loses its end. The words next to the target are kept.
- **Over-length target:** the input grows to fit the whole target, with both neighbours empty, up to the encoder's 512-token limit. The longest target is 186 tokens, so the limit is never reached. If a target ever exceeded it, the build would stop and list the sentence instead of cutting it silently.
- P3 does no padding: the assembler returns inputs at their real length, so P6 can pad per batch and group inputs of similar length.
- The report covers three tokenizers: DistilBERT (main), DeBERTa-v3-base (E1) and ModernBERT-base (fallback).
- **Trigger:** if more than 10% of DistilBERT windows lose any neighbour text, it goes to the team before P6 starts. A different length changes the recipe for every run. The measured share is 1.6–1.8%, so 128 stands.

## 4. Text and leakage

- **Spacing clean-up.** P3 takes P1's text and cleans only its spacing, with no lowercasing or other change:
  - runs of spaces become one space;
  - the space before closing punctuation or a closing bracket is removed, and so is the space after an opening bracket;
  - emoticons such as ":)" and ":(" keep their space.
- **Why it is needed:** cutting out Goodreads' markers left traces, such as "He dies  at the end ." with a double space and a space before the full stop.
  - 3,039 sentences have one of these two traces, and 29.6% of them are tagged, against 3.09% overall. They appear in 26.6% of the sentences that start a tagged run.
  - In the reviews that could be aligned with the raw text (all four P2 samples), 95% of the tagged sentences with odd spacing sit exactly where a marker was cut.
- **Which models it would affect:** DistilBERT's tokenizer ignores spacing, so its input does not change at all. DeBERTa-v3 (2,667 sentences, 15.9% tagged) and ModernBERT (4,113 sentences, 23.5% tagged) read the traces as different tokens. Without the clean-up, E1 would have a shortcut to the tags that the main model lacks, and the comparison between encoders would be unfair. These counts come from the Hugging Face tokenizers (`results/p3/spacing_tokens.csv`).
- **Effect:** the clean-up changes 1.03% of sentences, changes no letter, digit or punctuation mark, and leaves none of the two traces.
- **One shared function** does this for the targets, the neighbours and the annotation view. Anything else that reads raw spacing or punctuation should call it too: C1's word splitter, the LLM labels, the demo, and any baseline that counts characters or punctuation. P1's table and P2's frozen split are not rebuilt.
- **Leakage gate:** the site's own markup ("(view spoiler)", "(hide spoiler)", "View Spoiler >>") is the tagging mechanism itself. A neighbour that contains it gives away the label of the next sentence. P1 strips it, so the feature baselines get the same text, and none is left in P2's samples. P3 still checks that it appears in zero windows, and that no trace of the cut remains in the spacing. A naive search also matches "review spoiler-free", so the check looks for the exact markup forms.
- Warnings that reviewers write themselves ("spoilers ahead", "this review is spoiler-free") are not leakage: a reader sees them too. They stay in, and the report counts them by tag, because they say more about tagging habits than about spoiler content (relevant to H4 and H5).

## 5. Outputs

| Output | Where | Contents |
|---|---|---|
| Context table, one each for train, validation and test | `data/p3/` (gitignored: it holds review text) | sentence ID, review ID, split, sentence index, review length in sentences, left, target and right text, has-left and has-right flags, tag, the split hash it was built from |
| Evaluation flags | two columns added to `data/eval/sentences.parquet`, never used as model input | `position` (`first`, `middle`, `last`, `only`) and `tag_run` (`start`, `inside`, `untagged`), for every validation and test sentence |
| Annotation view | `data/p3/annotation_view.parquet` (gitignored), validation and test | `sentence_id`, `work_id`, `left2`, `left1`, `target`, `right1`, `right2`: never truncated, by the same neighbour rule. Validation is included because P2 prepared plot summaries for validation books for the audit pilots |
| Manifest | `results/p3/`, committed | template and clean-up versions, tokenizer names and versions, budget and truncation rule, split hash, row counts, a content hash for each table |
| Truncation and context report | `results/p3/`, committed, numbers only, no review text | per tokenizer and split: length distribution (p50, p90, p95, p99, max); share of windows with the left neighbour cut, the right cut, both cut, or a neighbour dropped entirely; over-length targets; each broken down by tag and by position. Context diagnostics: tag-run statistics, edge and single-sentence shares, neighbour warning rates by tag, and the number of sentences the clean-up changed, by tag |

The paths and column names follow Hieu's `docs/interfaces.md`, which his P7 and P8 code already reads (on the `Hieu` branch, not merged yet).

**Order matters for the flags.** P2's script rewrites `data/eval/sentences.parquet` without them on every run, so P3 adds them after P2, and again whenever P2 is rerun.

The content hash is taken over the rows, not the Parquet file, because the same rows can give different file bytes on another machine.

Every P6 run logs the context-table hash next to the split hash and the seed.

## 6. Why the diagnostics matter

- **Tags come in runs.** A sentence right after a tagged one is tagged 83% of the time, against under 1% otherwise. A context model can score well on the tags just by noticing that it is inside a tagged block: that reflects how reviewers tag, not references being resolved. The tag-side gain in H4 is inflated by this. Proposal for P7 (Hieu): report the D2 vs D1 gain separately for sentences that start a tagged run and for those inside one. P3 supplies the flags.
- **The run-start comparison is secondary.** The test pool has 656 run starts among 3,345 tagged sentences, so its intervals will be wide. They are also mixed: of the 617 that could be aligned with the raw text, 45% are only partly spoiler and 24% are less than half spoiler, because the marker often opens mid-sentence. Inside a run, only 4% are partial. A small or unclear run-start gain is not evidence against context.
- **Edges carry position information.** An empty neighbour tells the model that the sentence opens or closes the review, which D1 never sees, and position predicts tags: in the test pool the tag rate is 0.13% for first sentences, 3.78% for middle ones and 1.67% for last ones. Proposal: also report H4 on middle sentences only, as a robustness check. That leaves out 15% of the test pool.
- **Truncation differs by class.** Tagged windows are longer, so they lose more context. If the gap is material, it goes in the report's limitations.
- **Annotators see ±2, models see ±1.** A spoiler that needs the second sentence back is invisible to every ±1 model. That is intended, since the audit measures what is really a spoiler. Proposal for Hieu: state it in the pre-registration and expect such cases under the "context-dependent" type.

## 7. Interfaces with other stages

| Consumer | Uses from P3 |
|---|---|
| P4 and P5 (Trung) | Nothing: they work on single sentences. **Proposal, to agree with Trung:** let P4 and P5 start as soon as P2 is frozen, in parallel with P3, which shortens the critical path. The pipeline diagram stays as it is until the team agrees. |
| P6: D1, D2 (M0 to M7), E1 (Thanh) | The assembler: the ±1 template, blanked for D1 |
| C1 and C2 (Thanh, extensions) | Only the sentence order within each review, which the P1 table already holds |
| B1 (extension) | Outside P3. When B1 is built, its description slot must leave the P3 window intact and cut the description first. |
| P7 (Hieu) | `position` and `tag_run` in `data/eval/sentences.parquet`, for the stratified H4 results |
| P8 annotation page and LLM labels (Hieu) | The ±2 annotation view, for the test pool and the validation books used in the pilots |
| P10 demo (Hieu) | Outside P3. Noted as a risk: a demo that builds its own inputs will score differently from training. |

## 8. Done when

- Every train, validation and test sentence has exactly one window, and the row counts match P2's (200,002, 100,008 and 100,004). The review-disjoint split has none.
- No target is truncated, for any of the three tokenizers (a hard check).
- Every neighbour has the same review ID and split as its target.
- No site markup, double space or space before closing punctuation appears in any window or in the annotation view.
- Every validation and test sentence has both evaluation flags and a row in the annotation view.
- Rebuilding gives the same content hash.
- The report is committed, and DistilBERT's neighbour-loss rate is under 10%, or the team has decided what to do about it.
- The tests pass in CI.

## 9. Tests

- Windows for the first, a middle and the last sentence, and for a single-sentence review. The target stays in the second segment when the left neighbour is empty.
- A long neighbour is cut at its far end, and a short neighbour hands its unused budget to the other.
- An over-length target makes the input grow and leaves both neighbours empty.
- The target's tokens are exactly those of the cleaned target on its own.
- The clean-up removes the traces, keeps emoticons, changes nothing but spaces, and gives the same result when run twice.
- Cleaning leaves DistilBERT's tokens unchanged.
- The build refuses the review-disjoint table and stops on an empty sentence.
- D1's template is D2's with the neighbours empty.
- The ±2 view is never truncated and follows the same neighbour rule.
- Shuffling the table's rows changes no window, and no neighbour crosses a review.
- Rebuilding gives an identical result.

P3 runs on a CPU and takes minutes: tokenizing about 400k windows with fast tokenizers, three times.

## 10. Build plan

**Start when all of these hold** (status on 24 December 2026):
- **Met:** P2's split tables are frozen, the split hash is recorded, and P2's leakage gate has passed.
- **Met:** P1's text has the site markup stripped (§4).
- **Met:** P1 and P2 have been run on the machine that builds P3, and the three tokenizers are pinned (`requirements.txt` and `configs/p3_context.yaml`).
- **Open (P0):** the CI workflow is written (`.github/workflows/tests.yml`), but it first runs when it is pushed.

**Status on 24 December 2026:** steps 1 to 6 are built and run. DistilBERT's neighbour-loss rate is 1.6–1.8%, so the length stays at 128. Still to do: commit the report and manifest, run the tests in CI, and the hand-off in step 7.

| Step | Work | Output | Gate before the next step |
|---|---|---|---|
| 1 | Entry check: read P2's manifest, match the split hash and the row counts, confirm every review is complete and no sentence is empty | short entry note in the report | hash and counts match; anything incomplete or empty goes back to Trung |
| 2 | Shared spacing clean-up (§4); neighbour lookup from the P1 table; context tables for train, validation and test | context tables (§5) | row counts match the splits; no window crosses a review; no site markup or spacing trace |
| 3 | Build the ±2 annotation view for validation and test; add `position` and `tag_run` to the evaluation table | annotation view; evaluation flags | same neighbour rule and clean-up as step 2; nothing truncated; no flag missing |
| 4 | Assembler for the three tokenizers: the template (§2), the 128-token rule (§3), D1's blanked mode and the target-token output | assembler, used by P6 | §9 tests pass in CI |
| 5 | Build the truncation and context report and the manifest; run every §8 check | committed report and manifest | all §8 checks pass |
| 6 | Decision point: DistilBERT's neighbour-loss rate | team decision only if it is over 10% | agreed length (128 unless the team changes it) |
| 7 | Hand-off: Hieu gets the annotation view and the evaluation flags (with the H4 and pre-registration proposals in §6); Trung gets the shared clean-up function and the leakage result; the P6 config logs the context hash; P3 is ticked in the milestone checklist in `pipeline.md` and on Notion | P3 milestone ticked | P6's first timed M0 run can start |

**Files:** `src/spoiler_shield/data/context.py` and `spacing.py`, `configs/p3_context.yaml`, `scripts/p3_context.py`, `tests/test_p3_context.py` and `test_p3_spacing.py`, and the report and manifest under `results/p3/`.
