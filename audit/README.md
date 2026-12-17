# audit/

The blinded human audit (P8, designed by Hieu; annotated by everyone).

**Nothing in this folder may contain review or sentence text**, only IDs, labels and design documents (CLAUDE.md). Item text lives in `data/audit/`, which is gitignored.

| Path | What | Who writes it |
|---|---|---|
| `guideline.md` | annotator guideline, versioned | Hieu |
| `preregistration.md` | design, seeds, hypotheses; DRAFT until registered, then frozen | Hieu drafts, all sign |
| `deviations/` | dated notes on any change after registration | whoever deviates |
| `frames/` | sampling frames: sentence IDs, strata, inclusion probabilities | Trung |
| `items/` | item manifests: `item_id` → `sentence_id` | `scripts/p8_prepare_batch.py` |
| `assignments/` | who labels which item, in what order | `scripts/p8_prepare_batch.py` |
| `annotations/<batch>/` | one CSV per annotator, plus adjudications and disagreements | the annotation page, `scripts/p8_agreement.py` |
| `llm_labels/` | zero-shot LLM labels | `scripts/llm_label.py` |

How a batch runs:
1. **Prepare**: `python scripts/p8_prepare_batch.py --config configs/annotation_<batch>.yaml`
2. **Annotate**: `streamlit run app/annotate.py -- --config configs/annotation_<batch>.yaml`
3. **Agreement and disagreements**: `python scripts/p8_agreement.py --config configs/annotation_<batch>.yaml`

Try the page now with invented items: `streamlit run app/annotate.py -- --config configs/annotation_mock.yaml`
