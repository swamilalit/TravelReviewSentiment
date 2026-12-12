# Test-set comparison (1831 reviews, 17.6% negative)

| Model | accuracy | macro_f1 | negative_recall | negative_f1 | negative_pr_auc | roc_auc | ms / review |
|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.9634 | 0.9377 | 0.9130 | 0.8977 | 0.9693 | 0.9924 | 0.099 (CPU) |
| DistilBERT, fine-tuned | 0.9612 | 0.9351 | 0.9286 | 0.8939 | 0.9736 | 0.9923 | 8.408 (M1 GPU) |
| Ensemble (mean of both) | 0.9650 | 0.9409 | 0.9255 | 0.9030 | 0.9773 | 0.9942 | sum of both |

Reviews longer than 256 tokens (truncated for DistilBERT): 10.3%; median length 102 tokens.
