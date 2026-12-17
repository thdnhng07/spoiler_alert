# Pre-registration: blinded audit of Goodreads spoiler tags

> **Status: DRAFT, not registered.** Drafted 2026-12-17 by Hieu (P8) from the pipeline plan, for the team to edit.
>
> It becomes binding when all three of us sign below and commit it with the status changed to REGISTERED. That happens after the pilots pass the κ gate and **before any audit sample is drawn**. After that this file is never edited; deviations go in separate dated notes, `audit/deviations/YYYY-MM-DD-<topic>.md` (CLAUDE.md).
>
> Sign-off: [ ] Hieu · [ ] Thanh · [ ] Trung. Registered on: ____ in commit ____.

Markers used below:
- **[CHECK]** must be copied word for word from the proposal (`spoiler_shield_proposal.tex`, kept outside this repo) before registration. I did not have the proposal while drafting, so these are left blank rather than guessed.
- **[OPEN]** needs a team decision. Section 11 lists them all.

## 1. Purpose

Reviewers tag their own spoilers, and many spoilers go untagged. The audit asks humans, blind to the tags, to label a sample of test sentences, in order to estimate:

1. how many spoilers the tags miss;
2. whether some kinds of spoiler are missed more often than others;
3. how many spoilers hide among the "hard negatives" that mining would train on;
4. whether ranking models by the tags gives the same order as ranking them by human labels.

## 2. Definitions

- **Spoiler**: as defined by `audit/guideline.md`, in the version frozen at registration: v___.
- **c**: the label frequency, P(tagged | spoiler).
- **c_E, c_U**: c among explicit spoilers and among subtle spoilers. **[CHECK]** where context-dependent spoilers go: in U, or reported separately.
- **ρ**: the share of spoilers in the mined negative set, i.e. untagged sentences in the top 2% by ĝ.
- **False-tag rate**: the share of tagged sentences that annotators judge not to be spoilers.
- **ĝ**: the SBERT + LR tag-likelihood model trained on all of train (P5), applied to the test pool. Not the cross-fitted training version.

## 3. Population and frame

- **Audit books**: about 50 test works that have a plot summary, frozen in P2. The book list's file name and hash go here at registration: ____.
- **Frame**: every test-pool sentence of the audit books (P2), with its tag and its ĝ.
- **Ownership**: frames, inclusion probabilities and Horvitz–Thompson weights come from Trung (P5/P8); samples are drawn from them with the seeds in section 5.

## 4. Pilots (excluded from every estimate)

- **Size**: pilot 1 and pilot 2 have 60 sentences each.
- **Source**: books **outside** the audit-book list, so that no audit sentence is seen before registration. **[OPEN]** Train or validation books? Either way, the pilot books need plot summaries.
- **Labelling**: every annotator labels every pilot sentence.
- **Gate**: Fleiss' κ ≥ 0.6 on spoiler yes/no. If the gate fails, the guideline is revised and another 60 sentences are drawn from new books.
- **Use**: pilot labels are never used for estimates, model selection or thresholds.
- **Seeds**: in the table in section 5.

## 5. Samples and seeds

| Sample | Frame | Size | Design | Seed label (`spoiler-shield/audit/…`) | Seed |
|---|---|---|---|---|---|
| Pilot 1 | non-audit books (section 4) | 60 | simple random | `pilot1_sample` | 1423775858 |
| Pilot 2 | non-audit books (section 4) | 60 | simple random | `pilot2_sample` | 2249732233 |
| Mined | untagged audit-book sentences in the top 2% by ĝ (the training rule for H, applied to test books) | 150 | **[CHECK]** simple random without replacement | `mined_sample` | 3504051433 |
| Prevalence, tagged | tagged audit-book sentences | 40 | simple random without replacement | `prevalence_sample` | 954931414 |
| Prevalence, untagged | untagged audit-book sentences in four ĝ strata | 60 / 80 / 80 / 40 | stratified simple random | `prevalence_sample` | 954931414 |
| Pairwise M1 vs M4 | top-5% symmetric difference of the two models' test rankings on the audit books | 150 | **[CHECK]** | `pairwise_M1_vs_M4` | 2478956664 |
| Pairwise sentence-only vs M0 | the same, for DistilBERT on the sentence alone vs M0 | 150 | **[CHECK]** | `pairwise_D1_vs_M0` | 3956160485 |

- **Seed rule**: seed = first 32 bits of SHA-256 of the full label, e.g. `spoiler-shield/audit/mined_sample`. The code is `src/spoiler_shield/audit/seeds.py`, and anyone can recompute the seeds. A test pins these values so they cannot drift.
- **Annotator assignment**: uses `assignment/<batch>`. It does not affect any estimate.
- **ĝ strata** **[OPEN]**:
  - the cut points (for example ĝ quantiles among untagged audit-book sentences);
  - which stratum gets which of 60/80/80/40 (from low ĝ to high, or the reverse).
- **Pairwise frame** **[CHECK]**:
  - whether it includes tagged sentences;
  - how the 150 are split between the two sides of the symmetric difference;
  - whether a recall ratio also needs the intersection's spoiler count, and from which sample it comes.
- **Pairwise checkpoints**: the samples use each model's final checkpoint, chosen on validation tags only (P6/P7), with one seed per model. **[OPEN]** Which seed?
- **Overlaps**: a sentence drawn by more than one sample is labelled once and keeps each sample's inclusion probability.
- **Total**: about 870 audit sentences before overlaps, plus the pilots.

## 6. Blinding and annotation

- **Shown**: annotators see the book title, the publisher description, the plot summary, two sentences before and after the target (never truncated), and the target sentence.
- **Never shown**: the tag, the sample, the stratum, any model or score. The page enforces this by accepting only the visible columns (`src/spoiler_shield/audit/blinding.py`).
- **Item IDs and order**: IDs are opaque hashes, and each annotator's items come in their own shuffled order.
- **Context mismatch**: annotators see ±2 sentences while models see ±1 (P3). Cases that need the wider context are expected under the "context-dependent" type.
- **Labels**: spoiler yes/no; type (explicit, subtle or context-dependent); confidence 1–3; and an "unreadable" flag.
- **Assignment**: each annotator labels a third of each sample, and 20% of each sample is labelled twice. Disagreements on yes/no, or on the type of a spoiler, are adjudicated by the third annotator, who does not see who said what.
- **LLM labels**: Qwen2.5-7B-Instruct, zero-shot, gets the same visible fields. The prompt version, model revision and quantization are frozen at registration: ____.

## 7. Estimation

- **Weights**: every audited sentence is weighted by N_h / n_h within its sample and stratum (Horvitz–Thompson).
- **ρ̂ with its standard error**: from the mined sample. **[CHECK]** the SE formula.
- **ĉ and the bound c⁺**: from the prevalence sample. c⁺ uses Bonferroni-adjusted Clopper–Pearson limits. **[CHECK]** which limits are combined, how many intervals the adjustment covers, and α.
- **c_E and c_U**: from the prevalence sample, using the annotators' types.
- **False-tag rate**: from the 40 tagged sentences.
- **Recall ratios**: at β = 5% for each pre-registered pair, from the pairwise samples.
- **Weighted precision**: for every model, from the prevalence sample.
- **LLM agreement**: Cohen's κ between the LLM labels and the final human labels.
- **Headline**: Kendall τ between the model ranking on the tags (P7) and the ranking on the audit. **[CHECK]** which metric ranks the models on each side.

## 8. Hypotheses and decision rules

| | Claim | Estimate | Supported if |
|---|---|---|---|
| H1 | Tags miss at least 10% of spoilers. | c⁺ | c⁺ < 0.9 |
| H2 | Subtle spoilers are tagged less often than explicit ones. | c_U vs c_E | **[CHECK]** for example: the one-sided 95% interval for c_E − c_U lies above 0 |
| H3 | Mined negatives are contaminated, and a treatment that does not assume "untagged = negative" beats mining. | ρ̂; recall ratio M4 vs M1 | ρ̂ ≥ 0.10 and M3 or M4 beats M1 **[CHECK]** the margin. **[OPEN]** Only M1 vs M4 has a pairwise sample. Either restate H3 for M4 only, or register an M1 vs M3 pair (+150 sentences). |
| H4 | Context helps more on the audit than on the tags. | recall ratio M0 vs sentence-only, on the audit and on the tags | **[CHECK]** the rule. P7 also reports the tag-side gain separately for tagged-run starts and run insides, and on middle sentences only, because tags come in runs (P3 note). |
| H5 | The reviewer tag rate helps on the tags but not on the audit. | AP gain on tags (P7); weighted-precision gain on the audit | **[CHECK]** the rule. The "not on the audit" half is a null claim: if the audit difference cannot be told apart from the minimum detectable effect, this half is reported as unresolved. |

## 9. Power, and results reported as unresolved

- **Power**: the minimum detectable effect for each test at the registered sizes comes from the audit-power simulation (`simulation/`, which P0 copies in). The values are pasted from its output file at registration, never typed by hand: ____.
- **Below the stated power**: a difference smaller than the stated power is reported as **unresolved**, not as "no effect" (CLAUDE.md).

## 10. What never happens

- No model, checkpoint or threshold is chosen on audit labels or on test tags.
- No sample is redrawn, and no labelled item is dropped, except by the exclusion rule below.
- c for M2 and M4 is used as a sensitivity range (audit lower bound, ĉ, c⁺), never picked by an audit score.
- **Exclusions [OPEN]**: are items flagged unreadable kept with their best-guess label, or excluded and the weights adjusted?

## 11. Open decisions before registration

1. **Pilot books** (section 4): train or validation books outside the audit list, and who fetches their plot summaries.
2. **ĝ strata** (section 5): the cut points, and which stratum gets 60/80/80/40.
3. **Pairwise samples** (section 5):
   - the design: tagged sentences in or out, how the 150 split across the two sides, and the intersection term;
   - which seed's checkpoint each model uses.
4. **H2, H4, H5** (section 8): decision rules and margins (copy them from the proposal).
5. **H3** (section 8): drop M3, or add an M1 vs M3 pair.
6. **Unreadable items** (section 10): keep or exclude.
7. **The [CHECK] items**: copy every one from the proposal.
8. **MDE values** (section 9): from the simulation output.
