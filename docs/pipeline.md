# Spoiler Shield: pipeline plan

The proposal is that spoiler tags on Goodreads are positive-unlabeled data, and that reviewers tag some kinds of spoiler more often than others. If so, two things follow. Hard negative mining can train on hidden spoilers. And scoring models against the tags can rank them in the wrong order. The project holds the encoder fixed and varies how untagged sentences are treated. It then compares model rankings on the tags with rankings on a blinded human audit.

This document is the plan only. It contains no implementation code. Stage owners follow the split the team agreed on 16 December 2026, which replaces the roles in the proposal's acknowledgements.

Owner colours in the diagrams: **blue** Trung (data, feature baselines, ĝ) · **green** Hieu (test scoring and evaluation, audit design, LLM, simulation, demo) · **amber** Thanh (GitHub and repo, context windows, neural training) · **purple** everyone (annotation, audited analysis, report).

## 1. High-level pipeline

```mermaid
flowchart LR
    P0["P0 Repo and environment hygiene"] --> P1["P1 Ingest and EDA"]
    P1 --> P2["P2 Work-grouped splits"]
    P2 --> P3["P3 Context windows"]
    P3 --> P4["P4 Feature baselines"]
    P3 --> P5["P5 Cross-fitted ĝ, mined set H, flagged set F"]
    P5 --> P6["P6 Neural training"]
    P5 --> P8a["P8a Audit part 1: pre-registration, pilots, prevalence and mined samples"]
    P8a -->|"ĉ and c⁺"| P6
    P4 --> P7["P7 Test scoring and tag-based metrics"]
    P6 --> P7
    P7 --> P8b["P8b Audit part 2: pairwise samples"]
    P8a --> P9["P9 Audited analysis, H1 to H5"]
    P8b --> P9
    P7 --> CMP{{"Ranking comparison: tags vs audit"}}
    P9 --> CMP
    CMP --> P10["P10 Simulation, report, demo"]

    classDef trung fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef hieu fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef thanh fill:#fef3c7,stroke:#b45309,color:#0f172a
    classDef team fill:#f3e8ff,stroke:#7e22ce,color:#0f172a
    class P1,P2,P4,P5 trung
    class P7,P8a,P8b hieu
    class P0,P3,P6 thanh
    class P9,CMP,P10 team
```

**Critical path.** The prevalence and mined audit samples need only ĝ from P5, so they are annotated while P6 trains. Their ĉ and c⁺ feed the M2 and M4 runs. Only the pairwise sample waits for every model to be scored in P7.

## 2. Stages

| Stage | Owner | Inputs | Outputs | Done when |
|---|---|---|---|---|
| P0 Repo and environment hygiene | Thanh | current repo | ignored data folders; pinned environment matching Colab; download script driven by config that also fetches `goodreads_books.json.gz` and verifies files; simulation scripts in `simulation/`; GitHub: branches, PR reviews and merges, CI running `tests/` | a fresh clone plus setup rebuilds `datasets/` and every integrity check passes |
| P1 Ingest and EDA | Trung | spoiler file, raw file, book metadata | sentence-level Parquet table; EDA notebook; corpus stats table | counts match the paper (1,378,033 reviews, 25,475 books, 18,892 users, 17,672,655 sentences, 3.22% tagged) or the differences are explained |
| P2 Splits and sampling | Trung | sentence table with `work_id` | 80/10/10 split grouped by work (~200k train sentences, validation, ~100k test pool); review-disjoint split; frozen list of ~50 audit books | leakage checks pass; split hash recorded |
| P3 Context windows ([detailed plan](p3-context-windows.md)) | Thanh | train, validation and test tables (not the review-disjoint split) | ±1-sentence context for every sentence; ±2 annotation view and evaluation flags for validation and test; truncation report at 128 tokens | the target is never truncated; every window stays in its review; no site markup or spacing trace of it; report and manifest committed |
| P4 Feature baselines | Trung | train and validation splits | structural LR; TF-IDF + LR on both splits; + DF-IIF; + reviewer tag rate; SBERT + LR | tuned on validation tags; test scores written |
| P5 Cross-fitted ĝ | Trung | training sentences | out-of-fold ĝ; H (top 2% of untagged); random control; F; provisional ĉ; mined audit pool on test books | overlap of H and F reported |
| P6 Neural training | Thanh | context windows, H, F, audit bounds on c | 11 core configs × 3 seeds, plus the extensions (§5) | every run logs config, split hash and seed; selection uses validation tags only |
| P7 Test scoring and tag metrics | Hieu | every model and seed | score table; AP and lift over tag rate; P/R/F1; share of text hidden at 90% recall; bootstrap CIs over books | all models scored |
| P8 Audit | Hieu (everyone annotates) | ĝ strata, model scores | pre-registration; guideline; 2 pilots; mined (150), prevalence (300) and pairwise (2 × 150) labels | κ ≥ 0.6; 20% double-labelled and adjudicated |
| P9 Audited analysis | everyone | audit labels, inclusion probabilities | ρ̂, ĉ, c⁺, c_E, c_U, false-tag rate, recall ratios, weighted precision, LLM agreement, Kendall τ between the tag and audit rankings | H1–H5 decided; gaps below the stated power marked unresolved |
| P10 Simulation, report and demo | Hieu (simulation, demo); everyone (report, slides) | all results | simulation re-run at the audited values; ICML-format report; slides; Streamlit demo | submitted |

**Audit work.** Hieu designs the audit: the pre-registration, the guideline and the pilots. Everyone annotates a third of each sample, and 20% of items are labelled twice. The audited analysis and the H1–H5 decisions (P9) are done together. Each piece of audit code sits with the stage it draws on:
- **Trung:** sampling frames, inclusion probabilities and Horvitz–Thompson weights, from ĝ and the audit book list.
- **Hieu:** the pairwise samples, drawn from the score table; LLM labels on the audited sentences; the annotation page, which lives in `app/` with the demo.
- **Thanh:** feeding the audited ĉ and c⁺ into the M2 and M4 runs.

## 3. Low level: data and splits (P0–P2)

```mermaid
flowchart TD
    subgraph RAW["Raw files in datasets/ (gitignored)"]
        R1["goodreads_reviews_spoiler.json.gz: sentence tags"]
        R2["goodreads_reviews_spoiler_raw.json.gz: raw text with spoiler markers"]
        R3["goodreads_books.json.gz: description, work_id, series"]
        R4["CMU Book Summary Dataset, Wikipedia as fallback"]
    end
    R1 --> ING["Stream parse in chunks"]
    ING --> ST["Sentence table (Parquet): review, book, user, position, text, tag"]
    R3 --> JOIN["Join book metadata"]
    ST --> JOIN
    JOIN --> STB["Sentence table with work_id and description"]
    R2 --> SEG["Measure spoiler spans that start or end mid-sentence"]
    ST --> SEG
    STB --> EDA["Reproduce corpus counts; EDA by position, user, book"]
    STB --> SPLIT["Group by work_id; stratify by popularity and genre; 80/10/10, seeded"]
    STB --> RD["Review-disjoint split for the memorization check"]
    SPLIT --> SAMP["Sample whole reviews; cap reviews per work; drop duplicates"]
    SAMP --> TR["Train: about 200k sentences"]
    SAMP --> VA["Validation"]
    SAMP --> TE["Test pool: about 100k sentences at the natural tag rate"]
    TE --> AB["Audit books: about 50 test works with a plot summary"]
    R4 --> AB
    TR --> LEAK{"Leakage gate: no work in two splits; everything fitted on train only"}
    VA --> LEAK
    TE --> LEAK
    LEAK -->|"pass"| FREEZE["Freeze split files and record the hash"]

    classDef trung fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef gate fill:#fee2e2,stroke:#b91c1c,color:#0f172a
    class ING,ST,JOIN,STB,SEG,EDA,SPLIT,RD,SAMP,TR,VA,TE,AB,FREEZE trung
    class LEAK gate
```

## 4. Low level: treatments of untagged sentences (P5–P6)

```mermaid
flowchart TD
    TR["Training sentences: tagged and untagged"] --> CF["SBERT + LR, 5-fold GroupKFold by work"]
    CF --> G["Out-of-fold ĝ for every training sentence"]
    G --> H["H: top 2% of untagged sentences by ĝ"]
    G --> RC["Random control: same size, random untagged"]
    G --> F["F: untagged with ĝ above the mean ĝ of tagged sentences"]
    AUD["Audit part 1: ĉ and bound c⁺"]
    LLM["Qwen2.5-7B-Instruct, zero-shot"]

    subgraph NEG["Untagged treated as negative"]
        M0["M0: weighted cross-entropy on tags"]
        M1["M1: upweight H as negatives"]
        M1C["M1 control: upweight the random set"]
        M6["M6: drop or soft-label LLM-flagged sentences in H, then upweight"]
    end
    subgraph FIX["Detect and correct likely errors"]
        M2["M2: soft target on 25, 50 or 100% of F"]
        M3["M3: remove F, then mine H from the rest"]
    end
    subgraph LOSS["Change the loss so untagged is never assumed negative"]
        M4["M4: nnPU with prior = tag rate / ĉ, over the audit range of c"]
        M5["M5: SAR-PU by EM, propensity on position, length and explicitness"]
        M7["M7: VPU, no class prior (optional)"]
    end

    TR --> M0
    H --> M1
    RC --> M1C
    H --> LLM
    LLM --> M6
    F --> M2
    AUD --> M2
    F --> M3
    G --> M3
    AUD --> M4
    TR --> M5
    TR --> M7

    M0 --> ENC["Same encoder and recipe for every treatment; 3 seeds; selection on validation tags"]
    M1 --> ENC
    M1C --> ENC
    M6 --> ENC
    M2 --> ENC
    M3 --> ENC
    M4 --> ENC
    M5 --> ENC
    M7 --> ENC

    classDef trung fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef thanh fill:#fef3c7,stroke:#b45309,color:#0f172a
    classDef team fill:#f3e8ff,stroke:#7e22ce,color:#0f172a
    classDef ext fill:#ecfeff,stroke:#0e7490,color:#0f172a,stroke-dasharray:4 3
    class TR,CF,G,H,RC,F trung
    class M0,M1,M1C,M2,M3,M4,ENC thanh
    class AUD team
    class M5,M6,M7,LLM ext
```

Dashed outlines are additions to the proposal. M1 and M2 treat largely the same sentences in opposite ways, and the audit decides between them.

## 5. Low level: training matrix (P4, P6, P7)

```mermaid
flowchart LR
    subgraph BASE["Feature baselines (P4)"]
        L1["Structural LR"]
        L2["TF-IDF + LR, book- and review-disjoint"]
        L3["TF-IDF + LR + DF-IIF"]
        L4["TF-IDF + LR + reviewer tag rate"]
        L5["Sentence-BERT + LR"]
    end
    subgraph NEURAL["Neural encoders (P6), each with 3 seeds"]
        D1["DistilBERT, sentence only: weighted CE"]
        D2["DistilBERT, ±1 context (main): M0 to M7 and the M1 control"]
        E1["E1 DeBERTa-v3-base, ±1 context: M0, M1, M4"]
        B1["B1 DistilBERT + book description: M0, M4"]
        C1["C1 SpoilerNet, BiGRU + attention over the review: with and without user bias"]
        C2["C2 Hierarchical transformer on SBERT embeddings: M0"]
    end
    LLM["Qwen2.5-7B zero-shot"]
    SC["Score table on the test pool: sentence × model × seed"]
    TAG["Tag metrics with bootstrap CIs over books (P7)"]
    AS["Audited sentences only (P9)"]

    L1 --> SC
    L2 --> SC
    L3 --> SC
    L4 --> SC
    L5 --> SC
    D1 --> SC
    D2 --> SC
    E1 --> SC
    B1 --> SC
    C1 --> SC
    C2 --> SC
    SC --> TAG
    LLM --> AS

    subgraph CUT["Priority if GPU time runs short"]
        K0["Core: 11 configs × 3 seeds"] --> K1["C2"] --> K2["C1"] --> K3["M5"] --> K4["M6"] --> K5["E1"] --> K6["B1"] --> K7["M7"]
    end

    classDef trung fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef hieu fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef thanh fill:#fef3c7,stroke:#b45309,color:#0f172a
    classDef team fill:#f3e8ff,stroke:#7e22ce,color:#0f172a
    classDef ext fill:#ecfeff,stroke:#0e7490,color:#0f172a,stroke-dasharray:4 3
    class L1,L2,L3,L4,L5 trung
    class D1,D2 thanh
    class E1,B1,C1,C2 ext
    class LLM,SC,TAG hieu
    class AS team
```

## 6. Low level: audit and hypotheses (P8–P9)

```mermaid
flowchart TD
    subgraph GUIDE["Annotation guideline"]
        V0["Guideline v0"] --> PI1["Pilot 1: 60 sentences"]
        PI1 --> REV["Revise guideline"]
        REV --> PI2["Pilot 2: 60 sentences"]
        PI2 --> KAPPA{"Fleiss κ ≥ 0.6?"}
        KAPPA -->|"no"| REV
    end
    KAPPA -->|"yes"| PRE["Pre-registration committed: H1 to H5, pairs, sizes, seeds"]

    G["ĝ on the test pool (P5)"]
    SCO["Model scores on the test pool (P7)"]

    subgraph SAMPLES["Samples from about 50 audit books, blind to tag, stratum and model"]
        S1["Mined pool, 150: the top-2% rule applied to audit books"]
        S2["Prevalence, 300: 40 tagged + 260 untagged in ĝ strata 60/80/80/40"]
        S3["Pairwise, 2 × 150: top-5% symmetric difference; M1 vs M4, sentence vs M0"]
    end
    PRE --> S1
    PRE --> S2
    PRE --> S3
    G --> S1
    G --> S2
    SCO --> S3

    S1 --> ANN["Label: spoiler yes or no; type explicit, subtle or context-dependent; confidence. 20% double-labelled and adjudicated"]
    S2 --> ANN
    S3 --> ANN
    ANN --> HT["Horvitz–Thompson weights N_h / n_h"]

    HT --> RHO["ρ̂ ± SE: contamination of mined negatives"]
    HT --> CB["ĉ and c⁺ from Bonferroni Clopper–Pearson limits"]
    HT --> CT["c_E and c_U by spoiler type"]
    HT --> FT["False-tag rate from the 40 tagged"]
    HT --> RR["Recall ratios at β = 5%"]
    HT --> WP["Weighted precision for every model"]
    ANN --> LA["LLM zero-shot agreement with annotators"]

    CB --> H1["H1: c⁺ below 0.9"]
    CT --> H2["H2: c_U below c_E"]
    RHO --> H3["H3: ρ̂ ≥ 0.10 and M3 or M4 beats M1"]
    RR --> H3
    RR --> H4["H4: context helps more on the audit than on tags"]
    WP --> H5["H5: reviewer tag rate helps on tags, not on the audit"]
    CB -.->|"feeds M2 and M4 training"| P6["P6"]

    H1 --> DEC["Decisions; gaps below the stated power reported as unresolved"]
    H2 --> DEC
    H3 --> DEC
    H4 --> DEC
    H5 --> DEC

    classDef trung fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef hieu fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef thanh fill:#fef3c7,stroke:#b45309,color:#0f172a
    classDef team fill:#f3e8ff,stroke:#7e22ce,color:#0f172a
    classDef hyp fill:#fee2e2,stroke:#b91c1c,color:#0f172a
    class ANN,HT,RHO,CB,CT,FT,RR,WP,LA,DEC team
    class G trung
    class V0,PI1,REV,PI2,PRE,S1,S2,S3,SCO hieu
    class P6 thanh
    class H1,H2,H3,H4,H5,KAPPA hyp
```

## 7. Models

### In the proposal

| # | Model | Kind | Signal | Question it answers |
|---|---|---|---|---|
| 1 | Structural LR | linear | position, lengths, capitals | How much of the signal is layout? |
| 2 | TF-IDF + LR | linear | 1–2-grams; review- vs book-disjoint | How much comes from memorizing books? |
| 3 | + DF-IIF | linear | SpoilerNet's item-specificity | Does it help on unseen books? |
| 4 | + reviewer tag rate | linear | SpoilerNet's user bias | Does it predict tagging habits rather than spoilers? (H5) |
| 5 | Sentence-BERT + LR | frozen encoder + linear | sentence semantics; also the cross-fitted ĝ | Semantic vs lexical signal |
| 6 | LLM zero-shot (Qwen2.5-7B-Instruct) | generative, untrained | no tags | Label-free reference (audit only) |
| 7 | DistilBERT, sentence | fine-tuned transformer | no context | Reference for the value of context |
| 8 | DistilBERT, context (M0) | fine-tuned transformer | ±1 sentence | Do the tags hide the value of context? (H4) |
| M1 | Hard negative mining + random control | treatment | top 2% of untagged upweighted | Does it train on hidden spoilers? |
| M2 | Confident learning, soft relabel | treatment | F relabelled at 25/50/100% | Does correcting likely errors help? |
| M3 | Clean, then mine | treatment | remove F, mine from the rest | Mining without contamination |
| M4 | nnPU | treatment (loss) | non-negative PU risk | Never assumes untagged means negative |

### Additions

| ID | Model | Group | What it tests | Rough cost |
|---|---|---|---|---|
| C1 | SpoilerNet re-implementation (word BiGRU + attention, then sentence BiGRU over the review; DF-IIF; user and item bias) | context | The published baseline itself; H5 in its native setting | low |
| C2 | Hierarchical transformer over cached SBERT sentence embeddings + position | context | Whether more context than ±1 sentence helps more on the audit than on tags | very low |
| M5 | SAR-PU by EM, with propensity on a restricted set of attributes (position, length, explicitness proxies) | PU treatment | The only treatment whose assumption matches the theory; gives c_E vs c_U without labels (H2) | about 1.5× M0 |
| M6 | Hard negatives filtered by the zero-shot LLM, then mined (as in RocketQA) | PU treatment | Whether a filter that needs no labels rescues hard negative mining | LLM on about 4k sentences |
| M7 | VPU (optional) | PU treatment | Removes the dependence on ĉ | about M4 |
| E1 | DeBERTa-v3-base, ModernBERT-base as fallback; runs M0, M1, M4 | stronger encoder | Whether the treatment ranking survives a stronger encoder | 2–3× per run, 9 runs |
| B1 | DistilBERT cross-encoder on (book description, context) | book-conditioned | A learned alternative to DF-IIF for unseen books; mirrors the annotation rule | about 2× M0 |

**Priority if GPU time runs short:** core, then C2, C1, M5, M6, E1, B1, M7.

**Considered and not recommended:**
- SDGNN dependency graphs: heavy parsing and off-thesis.
- DivideMix: complex, and built for images.
- QLoRA fine-tuning of an LLM: too costly on Colab.
- Domain-adaptive pretraining: needs the full 5 GB dedup file.

**Audit coverage.** The audit stays at about 870 sentences. The additions get tag metrics, weighted precision from the prevalence sample and, where they mine, their own ρ. They get no pairwise recall comparison unless a pair is pre-registered. An optional third pair, M0 vs C2, would add 150 sentences.

## 8. Design risks to address

1. **Edition leakage.** Splitting by `book_id` lets editions of one work leak across splits, so the split uses `work_id`.
2. **Where ρ is measured.** ρ is defined on the training-side H, but the audit covers test books. It is estimated by applying the same mining rule to the test books, and the report says so.
3. **c from the audit.** M2 and M4 take a scalar c from the test-book audit. Report the full sensitivity range and never pick a value by its audit score.
4. **Segmentation noise.** A spoiler span can start in the middle of a sentence. P1 measures how often.
5. **Series leakage.** `work_id` groups editions but not sequels. A series-grouped split serves as a robustness check.
6. **Reviewer tag rate.** It is estimated on training reviews only, and test users unseen in training get the prior.
7. **Pre-registration.** It is committed before any audit sampling; otherwise the claim to pre-registered hypotheses does not hold.

## 9. Data still needed

- `goodreads_books.json.gz` (UCSD Book Graph): descriptions, `work_id`, series.
- Plot summaries for the audit books: the CMU Book Summary Dataset, with Wikipedia as a fallback.
- `datasets/goodreads_reviews_dedup.json.gz` is now fully downloaded (5.3 GB; its size matches the server and the gzip check passes). The plan doesn't use it, so it can be deleted to save space.
