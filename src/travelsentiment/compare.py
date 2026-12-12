"""Build the model comparison table (reports/comparison.md) from saved test predictions.

    python -m travelsentiment.compare

Adds a 50/50 ensemble of TF-IDF and DistilBERT probabilities. The weights are fixed in
advance, not tuned, so the test set is still only used for scoring.
"""

from __future__ import annotations

import json

import numpy as np
from transformers import AutoTokenizer

from .baseline import REPORTS, build
from .data import load_splits
from .metrics import score
from .train import BASE_MODEL


def main() -> None:
    s = load_splits()
    y = s["test"]["label"].to_numpy()
    tfidf = build().fit(s["train"]["text"], s["train"]["label"])
    p_tfidf = tfidf.predict_proba(s["test"]["text"])[:, 1]
    p_bert = np.load(REPORTS / "distilbert_test_proba.npy")
    bert = json.loads((REPORTS / "distilbert.json").read_text())
    base = json.loads((REPORTS / "baseline.json").read_text())

    rows = [
        ("TF-IDF + logistic regression", score(y, p_tfidf), f"{base['ms_per_review_cpu']} (CPU)"),
        ("DistilBERT, fine-tuned", score(y, p_bert), f"{bert['ms_per_review_mps']} (M1 GPU)"),
        ("Ensemble (mean of both)", score(y, (p_tfidf + p_bert) / 2), "sum of both"),
    ]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    lengths = np.array([len(tok(t)["input_ids"]) for t in s["test"]["text"]])

    keys = ["accuracy", "macro_f1", "negative_recall", "negative_f1", "negative_pr_auc", "roc_auc"]
    lines = [
        f"# Test-set comparison ({len(y)} reviews, {1 - y.mean():.1%} negative)\n",
        "| Model | " + " | ".join(keys) + " | ms / review |",
        "|---|" + "---|" * (len(keys) + 1),
    ]
    for name, m, ms in rows:
        lines.append(f"| {name} | " + " | ".join(f"{m[k]:.4f}" for k in keys) + f" | {ms} |")
    lines.append(
        f"\nReviews longer than 256 tokens (truncated for DistilBERT): "
        f"{(lengths > 256).mean():.1%}; median length {int(np.median(lengths))} tokens."
    )
    (REPORTS / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
