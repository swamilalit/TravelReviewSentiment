"""One scoring function for every model, so the comparison table is apples to apples."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)


def score(y_true, p_positive, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true)
    p = np.asarray(p_positive, dtype=float)
    y_pred = (p >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        # Negative reviews are the minority (~16%) and the ones a hotel must act on.
        "negative_recall": round(float(recall_score(y_true, y_pred, pos_label=0)), 4),
        "negative_f1": round(float(f1_score(y_true, y_pred, pos_label=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        # Average precision for the negative class: how well we rank complaints first.
        "negative_pr_auc": round(float(average_precision_score(1 - y_true, 1 - p)), 4),
    }
