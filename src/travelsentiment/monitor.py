"""Drift monitoring for the deployed model.

    python -m travelsentiment.monitor --reference reports/reference.json --current batch.parquet

Labels arrive late (or never) in production, so we watch what we can see right away:
- the distribution of predicted p(positive)  -> Population Stability Index (PSI)
- the share of reviews predicted negative     -> complaint-rate shift
- review length                               -> input drift (new channel, new language, bots)

PSI rule of thumb: < 0.1 stable, 0.1-0.25 investigate, > 0.25 retrain or roll back.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BINS = np.linspace(0.0, 1.0, 11)


def psi(reference: np.ndarray, current: np.ndarray, bins: np.ndarray = BINS) -> float:
    ref = np.histogram(reference, bins)[0] / max(len(reference), 1)
    cur = np.histogram(current, bins)[0] / max(len(current), 1)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def profile(texts: pd.Series, p_positive: np.ndarray) -> dict:
    lengths = texts.str.split().str.len().to_numpy()
    return {
        "n": int(len(texts)),
        "p_positive": np.asarray(p_positive, dtype=float).round(4).tolist(),
        "negative_rate": round(float(np.mean(np.asarray(p_positive) < 0.5)), 4),
        "length_quantiles": np.quantile(lengths, [0.1, 0.5, 0.9]).round(1).tolist(),
        "lengths": lengths.tolist(),
    }


def compare(reference: dict, current: dict) -> dict:
    score_psi = psi(np.array(reference["p_positive"]), np.array(current["p_positive"]))
    len_bins = np.quantile(reference["lengths"], np.linspace(0, 1, 11))
    len_bins[0], len_bins[-1] = -np.inf, np.inf
    length_psi = psi(np.array(reference["lengths"]), np.array(current["lengths"]), len_bins)
    worst = max(score_psi, length_psi)
    status = "stable" if worst < 0.1 else "investigate" if worst < 0.25 else "alert"
    return {
        "status": status,
        "prediction_psi": round(score_psi, 4),
        "length_psi": round(length_psi, 4),
        "negative_rate_reference": reference["negative_rate"],
        "negative_rate_current": current["negative_rate"],
        "n_current": current["n"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True, help="profile JSON of the test set")
    ap.add_argument("--current", type=Path, required=True, help="parquet with a 'text' column")
    args = ap.parse_args()
    from .predict import Predictor

    ref = json.loads(args.reference.read_text())
    df = pd.read_parquet(args.current)
    preds = Predictor().predict(df["text"].tolist())
    cur = profile(df["text"], np.array([p.p_positive for p in preds]))
    report = compare(ref, cur)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] != "alert" else 2)


if __name__ == "__main__":
    main()
