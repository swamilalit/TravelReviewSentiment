# Model card: distilbert-tripadvisor

| | |
|---|---|
| Base model | `distilbert-base-uncased` (66M parameters) |
| Task | Binary sentiment of English hotel reviews: `negative` (1–2★) vs `positive` (4–5★) |
| Training data | [argilla/tripadvisor-hotel-reviews](https://huggingface.co/datasets/argilla/tripadvisor-hotel-reviews), CC BY-NC 4.0; 14,645 train / 1,831 val / 1,831 test after removing 3★ and duplicates |
| Training | 2 epochs, AdamW lr 3e-5, batch 32, max 256 tokens, 6% warmup + linear decay, class-weighted cross-entropy, best epoch by val macro-F1; 13.9 min on Apple M1 Pro (MPS) |
| Output | `p_positive` in [0, 1]; label = `positive` if ≥ 0.5 |

## Test results (1,831 reviews, 17.6% negative)

| Metric | DistilBERT | TF-IDF baseline |
|---|---|---|
| Accuracy | 0.961 | 0.963 |
| Macro F1 | 0.935 | 0.938 |
| Negative recall | 0.929 | 0.913 |
| Negative PR-AUC | 0.974 | 0.969 |
| ROC-AUC | 0.992 | 0.992 |

## Intended use

Ranking and triage of hotel reviews so people read complaints first. A human reads every flagged review before anything happens.

## Out of scope

Automated replies to guests; decisions about individual staff; non-English text; non-hotel domains without re-validation.

## Limitations and risks

- Training text is pre-processed: most function words removed, negations kept. Fully grammatical reviews are slightly out of distribution.
- 3-star (mixed) reviews were excluded from training, so the model is forced to pick a side on mixed reviews. Treat scores between 0.3 and 0.7 as "needs a human".
- Reviews over 256 tokens (10.3% of the test set) are truncated; complaints at the very end of a long review can be missed.
- Licence: the training data is non-commercial (CC BY-NC 4.0), so these weights are for non-commercial use.

## Monitoring

`travelsentiment.monitor` compares production batches against `reports/reference.json` (test-set profile): PSI on predicted scores and on review length, plus the negative-rate shift. PSI > 0.25 is an alert.
