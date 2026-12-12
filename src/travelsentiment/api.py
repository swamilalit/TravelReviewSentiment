"""FastAPI service.

    uvicorn travelsentiment.api:app --port 8000
    curl -s localhost:8000/predict -H 'content-type: application/json' \
         -d '{"reviews": ["Great view, friendly staff", "Mouldy bathroom, never again"]}'
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from .predict import Predictor

app = FastAPI(title="TravelReviewSentiment", version="1.0.0")


class PredictRequest(BaseModel):
    reviews: list[str] = Field(min_length=1, max_length=64)


class PredictItem(BaseModel):
    label: str
    p_positive: float


class PredictResponse(BaseModel):
    predictions: list[PredictItem]


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, predictor: Predictor = Depends(get_predictor)):
    preds = predictor.predict(req.reviews)
    return PredictResponse(
        predictions=[PredictItem(label=p.label, p_positive=p.p_positive) for p in preds]
    )
