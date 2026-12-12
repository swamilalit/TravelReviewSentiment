"""Inference wrapper used by the API and the command line.

python -m travelsentiment.predict "Room was dirty and the staff ignored us."
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "distilbert-tripadvisor"


@dataclass(frozen=True)
class Prediction:
    label: str
    p_positive: float


class Predictor:
    def __init__(self, model_dir: str | Path | None = None, max_len: int = 256):
        model_dir = model_dir or os.environ.get("MODEL_DIR", DEFAULT_MODEL)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.max_len = max_len

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[Prediction]:
        enc = self.tok(
            texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt"
        )
        p = torch.softmax(self.model(**enc).logits, -1)[:, 1].tolist()
        return [Prediction("positive" if x >= 0.5 else "negative", round(x, 4)) for x in p]


if __name__ == "__main__":
    for text, pred in zip(sys.argv[1:], Predictor().predict(sys.argv[1:]), strict=True):
        print(f"{pred.label:<8} p(positive)={pred.p_positive:.3f}  {text[:80]}")
