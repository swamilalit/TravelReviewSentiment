"""TF-IDF + logistic regression baseline. Any deep model has to beat this to justify its cost.

python -m travelsentiment.baseline
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .data import load_splits
from .metrics import score

REPORTS = Path(__file__).resolve().parents[2] / "reports"


def build():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"),
    )


def main() -> None:
    s = load_splits()
    model = build()
    t0 = time.perf_counter()
    model.fit(s["train"]["text"], s["train"]["label"])
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = model.predict_proba(s["test"]["text"])[:, 1]
    ms = (time.perf_counter() - t0) * 1000 / len(s["test"])
    result = {
        "model": "TF-IDF + LogisticRegression",
        **score(s["test"]["label"], p),
        "train_seconds": round(train_s, 1),
        "ms_per_review_cpu": round(ms, 3),
        "n_test": len(s["test"]),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "baseline.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
