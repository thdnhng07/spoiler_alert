# P3 Context windows: detailed plan

Owner: Thanh. This file expands the P3 row of [pipeline.md](pipeline.md). It is the plan only, with no code.

P3 sets the single input format for every context model (D2 with M0 to M7, E1) and for the sentence-only control D1. The H4 contrast, whether context helps more on the audit than on the tags, depends on these choices, so they are fixed here before any P6 run. Sections 1 to 9 are the specification; section 10 is the build plan for when the data splitting (P2) is finished.

Agreed scope: a target too long for the budget makes its input grow until the whole target fits. The builder also produces the ±2 annotation view for the annotation page. The B1 description slot and the demo are outside P3.

## What the data says

Sample: the first 40,000 reviews of `goodreads_reviews_spoiler.json.gz` (502,295 sentences). Counts are in whitespace words. WordPiece gives about 1.3 tokens per word, and the real report uses the tokenizers themselves.

| Measure | Value | Consequence |
|---|---|---|
| Sentence length: median / p99 / max | 13 / 47 / 158 words | A target almost never fills the 124-token content budget |
| Sentences over 90 words (about 124 tokens) | 0.003% | The grow-to-fit rule touches a handful of inputs |
| ±1 window: median / p95 / p99 | 39 / 80 / 103 words | 128 tokens is enough for most windows |
| Windows over 90 words | 2.4% | About 2–4% of windows will lose some neighbour text |
| Mean length, tagged vs untagged | 16.2 vs 14.5 words | Truncation will hit tagged windows more often, so it is reported by tag |
| Single-sentence reviews | 7.7% of reviews (median review: 7 sentences) | Context adds nothing for these |
| P(tagged ∣ previous sentence tagged) | 0.81 (0.007 if the previous one is untagged) | Tags come in runs (see §6) |
| "spoiler" in a neighbour, tagged vs untagged | 1.96% vs 0.75% | Reviewer warnings are a cue about tagging habits |
| Site markup left in the text ("(view spoiler)", "View Spoiler >>") | a handful | Label leakage (see §4) |

## Overview

```mermaid
flowchart LR
    ST["P1 sentence table (full reviews)"] --> NB["Neighbour lookup: same review, original sentence index"]
    SP["P2 frozen split tables"] --> NB
    NB --> CT["Context table per split: left, target, right"]
    NB --> AV["Annotation view: ±2, never truncated (test pool)"]
    CT --> AS["Assembler per tokenizer: template + 128-token rule"]
    AS --> D1["D1: same template, neighbours blanked"]
    AS --> D2["D2, E1: ±1 context, M0 to M7"]
    CT --> RP["Truncation and context report + manifest hash"]
    AV --> ANN["Annotation page (P8)"]

    classDef thanh fill:#fef3c7,stroke:#b45309,color:#0f172a
    classDef trung fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef hieu fill:#dcfce7,stroke:#15803d,color:#0f172a
    class NB,CT,AS,D1,D2,RP,AV thanh
    class ST,SP trung
    class ANN hieu
```

## 1. Which sentences are neighbours

- Every sentence in every split table gets exactly one window: train, validation, the test pool, and the review-disjoint split.
- The neighbours are the sentences directly before and after in the same review, found by the original sentence index in the P1 table. They are never taken from the split table's row order. Any filtering or de-duplication in P2 therefore leaves a sentence's neighbours unchanged. P2 samples whole reviews, so the two sources should agree, and a check confirms it.
- Adjacency is literal: a short sentence such as "Wow." is never skipped. A window then means the same thing everywhere, the annotation view included.
- A window never crosses a review boundary. At the start or end of a review, the missing neighbour is an empty string, not a placeholder word.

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
- **Over-length target:** the input grows to fit the whole target, with both neighbours empty, up to the encoder's 512-token limit. The longest sentence in the sample is about 210 tokens, so the limit is never reached. If a target ever exceeded it, the build would stop and list the sentence instead of cutting it silently.
- P3 does no padding: it stores the lengths so that P6 can pad per batch and group inputs of similar length.
- The report covers three tokenizers: DistilBERT (main), DeBERTa-v3-base (E1) and ModernBERT-base (fallback).
- **Trigger:** if more than 10% of DistilBERT windows lose any neighbour text, it goes to the team before P6 starts. A different length changes the recipe for every run. The expected share is 2–4%.

## 4. Text and leakage

- P3 uses P1's text unchanged, with no lowercasing or other normalisation, so every model sees the same text.
- **Leakage gate:** the site's own markup ("(view spoiler)", "(hide spoiler)", "View Spoiler >>") is the tagging mechanism itself. A neighbour that contains it gives away the label of the next sentence. The fix belongs in P1, so the feature baselines get the same cleaned text: Trung strips the markup there. P3 then checks that it appears in zero windows. A naive search also matches "review spoiler-free", so the check looks for the exact markup forms.
- Warnings that reviewers write themselves ("spoilers ahead", "this review is spoiler-free") are not leakage: a reader sees them too. They stay in, and the report counts them by tag, because they say more about tagging habits than about spoiler content (relevant to H4 and H5).

## 5. Outputs

| Output | Where | Contents |
|---|---|---|
| Context table, one per split | gitignored data folder (it holds review text) | sentence ID, review ID, split, sentence index, review length in sentences, left, target and right text, has-left and has-right flags, tag, the split hash it was built from |
| Evaluation flags | same table, never used as model input | position (first, middle, last, only), tag-run position (start of a tagged run, inside a run, untagged) |
| Annotation view | gitignored data folder, test pool | for each test-pool sentence: two sentences before and two after, never truncated, by the same neighbour rule |
| Manifest | committed | template version, tokenizer names and versions, budget and truncation rule, split hash, row counts, a content hash for each table |
| Truncation and context report | committed, numbers only, no review text | per tokenizer and split: length distribution (p50, p90, p95, p99, max); share of windows with the left neighbour cut, the right cut, both cut, or a neighbour dropped entirely; over-length targets; each broken down by tag and by position. Context diagnostics: tag-run statistics, edge and single-sentence shares, neighbour warning rates by tag |

Every P6 run logs the context-table hash next to the split hash and the seed.

## 6. Why the diagnostics matter

- **Tags come in runs.** A sentence right after a tagged one is tagged 81% of the time, against under 1% otherwise. A context model can score well on the tags just by noticing that it is inside a tagged block: that reflects how reviewers tag, not references being resolved. The tag-side gain in H4 is inflated by this. Proposal for P7 (Hieu): report the D2 vs D1 gain separately for sentences that start a tagged run and for those inside one. P3 supplies the flags.
- **Edges carry position information.** An empty neighbour tells the model that the sentence opens or closes the review, which D1 never sees, and spoilers sit later in reviews. Proposal: also report H4 on middle sentences only, as a robustness check.
- **Truncation differs by class.** Tagged windows are longer, so they lose more context. If the gap is material, it goes in the report's limitations.
- **Annotators see ±2, models see ±1.** A spoiler that needs the second sentence back is invisible to every ±1 model. That is intended, since the audit measures what is really a spoiler. Proposal for Hieu: state it in the pre-registration and expect such cases under the "context-dependent" type.

## 7. Interfaces with other stages

| Consumer | Uses from P3 |
|---|---|
| P4 and P5 (Trung) | Nothing: they work on single sentences. **Proposal, to agree with Trung:** let P4 and P5 start as soon as P2 is frozen, in parallel with P3, which shortens the critical path. The pipeline diagram stays as it is until the team agrees. |
| P6: D1, D2 (M0 to M7), E1 (Thanh) | The assembler: the ±1 template, blanked for D1 |
| C1 and C2 (Thanh, extensions) | Only the sentence order within each review, which the P1 table already holds |
| B1 (extension) | Outside P3. When B1 is built, its description slot must leave the P3 window intact and cut the description first. |
| P7 (Hieu) | Position and tag-run flags for the stratified H4 results |
| P8 annotation page (Hieu) | The ±2 annotation view |
| P10 demo (Hieu) | Outside P3. Noted as a risk: a demo that builds its own inputs will score differently from training. |

## 8. Done when

- Every sentence in every split has exactly one window, and the row counts match the split tables.
- No target is truncated, for any of the three tokenizers (a hard check).
- Every neighbour has the same review ID and split as its target.
- No site markup appears in any window.
- Rebuilding gives the same content hash.
- The report is committed, and DistilBERT's neighbour-loss rate is under 10%, or the team has decided what to do about it.
- The tests pass in CI.

## 9. Tests

- Windows for the first, a middle and the last sentence, and for a single-sentence review. The target stays in the second segment when the left neighbour is empty.
- A long neighbour is cut at its far end, and a short neighbour hands its unused budget to the other.
- An over-length target makes the input grow and leaves both neighbours empty.
- The target's tokens recover the target text exactly.
- D1's template is D2's with the neighbours empty.
- The ±2 view is never truncated and follows the same neighbour rule.
- Shuffling the table's rows changes no window, and no neighbour crosses a review.
- Rebuilding gives an identical result.

P3 runs on a CPU and takes minutes: tokenizing about 400k windows with fast tokenizers, three times.

## 10. Build plan, for when the data splitting (P2) is finished

**Start when all of these hold:**
- P2's split tables are frozen, the split hash is recorded, and P2's leakage gate has passed.
- P1's text has the site markup stripped (§4), or Trung has confirmed that there is none.
- P0 has set up the package layout, CI and an environment with the three tokenizers pinned.

**Can start before then:** the tests in §9, run on a few hand-made reviews, and the markup request to Trung.

| Step | Work | Output | Gate before the next step |
|---|---|---|---|
| 1 | Entry check: read P2's manifest, match the split hash, confirm every review in each split is complete (all sentence indices present) | short entry note in the report | hash matches; no incomplete reviews (any found go back to Trung) |
| 2 | Neighbour lookup from the P1 table; build the context table for each split, with the evaluation flags | context tables (§5) | row counts match the splits; no window crosses a review; no site markup |
| 3 | Build the ±2 annotation view for the test pool | annotation view | same neighbour rule as step 2; nothing truncated |
| 4 | Assembler for the three tokenizers: the template (§2), the 128-token rule (§3), D1's blanked mode and the target-token output | assembler, used by P6 | §9 tests pass in CI |
| 5 | Build the truncation and context report and the manifest; run every §8 check | committed report and manifest | all §8 checks pass |
| 6 | Decision point: DistilBERT's neighbour-loss rate | team decision only if it is over 10% | agreed length (128 unless the team changes it) |
| 7 | Hand-off: Hieu gets the annotation view and the evaluation flags (with the H4 and pre-registration proposals in §6); Trung gets the markup-check result; the P6 config logs the context hash; P3 is ticked in the milestone checklist in `pipeline.md` and on Notion | P3 milestone ticked | P6's first timed M0 run can start |

**Files, when built** (names provisional, pending the P0 layout): a context module in the shared package, a build step, a test file under `tests/`, and the report under `reports/`.
