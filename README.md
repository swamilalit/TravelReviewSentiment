# TravelReviewSentiment

**Flag negative hotel reviews automatically so a guest-relations team sees complaints first.** Fine-tuned DistilBERT vs a TF-IDF baseline on 18,307 TripAdvisor reviews, served as a FastAPI container with Kubernetes manifests, MLflow tracking and drift monitoring.

[![CI](https://github.com/swamilalit/TravelReviewSentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/swamilalit/TravelReviewSentiment/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## The problem

A hotel group gets thousands of reviews a month. About 1 in 6 is negative, and those are the ones that need a reply within a day. Reading every review doesn't scale, so the job is: **rank incoming reviews so complaints surface first, and miss as few of them as possible.** That sets the metrics: recall and PR-AUC on the *negative* class matter more than overall accuracy.

## Results

Held-out test set: 1,831 reviews, 17.6% negative, stratified and fixed (seed 42). Full table: [`reports/comparison.md`](reports/comparison.md).

| Model | Accuracy | Macro F1 | Complaints caught (neg. recall) | Neg. PR-AUC | ms / review |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 96.3% | 0.938 | 91.3% | 0.969 | 0.1 (CPU) |
| DistilBERT, fine-tuned (2 epochs) | 96.1% | 0.935 | **92.9%** | 0.974 | 8.4 (M1 GPU) |
| **Ensemble (mean of both)** | **96.5%** | **0.941** | 92.6% | **0.977** | both |

**What this says, and what I'd ship:**
- A well-tuned linear baseline is very hard to beat here. The dataset's text has most function words removed (`"room stayed cheapest night wished..."`), which strips much of the grammar transformers rely on; truncation is not the issue (only 10.3% of reviews exceed 256 tokens).
- DistilBERT catches 1.6 points more complaints, about 3 more per 1,000 reviews at this negative rate, at ~85× the inference cost.
- For a ranking queue, the **ensemble** is the best on every quality metric except recall. If cost dominates, ship TF-IDF; it's 0.1 ms per review on a CPU. This repo serves DistilBERT to show the full transformer path from training through monitoring.

## Architecture

```mermaid
flowchart LR
    subgraph Train["Train (offline)"]
        D[(TripAdvisor<br/>20,491 reviews)] --> P[Clean + label<br/>1-2★ neg, 4-5★ pos<br/>drop 3★]
        P --> S[Stratified 80/10/10 split]
        S --> B[TF-IDF + LR baseline]
        S --> T[DistilBERT fine-tune<br/>class-weighted loss]
        B & T --> M[(MLflow<br/>params, metrics)]
        T --> R[Best checkpoint<br/>by val macro-F1]
    end
    subgraph Serve["Serve (online)"]
        R --> A[FastAPI /predict<br/>Docker, non-root]
        A --> K[Kubernetes<br/>2-8 replicas, HPA]
    end
    subgraph Watch["Monitor"]
        A --> L[Prediction log]
        L --> PSI[PSI on scores + lengths<br/>complaint-rate shift]
        PSI -->|"> 0.25"| AL[Alert / retrain]
    end
```

## Quickstart

```bash
git clone https://github.com/swamilalit/TravelReviewSentiment.git && cd TravelReviewSentiment
uv venv && uv pip install -e ".[data,serve,dev]" mlflow

python -m travelsentiment.baseline          # 3 s: downloads data, builds splits, scores TF-IDF
python -m travelsentiment.train --epochs 2  # ~14 min on an M1 GPU (MPS), faster on CUDA
# or skip training and download the released weights (236 MB):
# curl -L https://github.com/swamilalit/TravelReviewSentiment/releases/download/v1.0.0/distilbert-tripadvisor.tar.gz | tar xz -C models/
python -m travelsentiment.compare           # writes reports/comparison.md

python -m travelsentiment.predict "Mouldy bathroom and rude staff" "Lovely view, would stay again"
uvicorn travelsentiment.api:app --port 8000
curl -s localhost:8000/predict -H 'content-type: application/json' \
     -d '{"reviews": ["Great breakfast", "Dirty sheets, never again"]}'
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare training runs
```

### Docker and Kubernetes

```bash
docker build -t review-sentiment .
docker run -p 8000:8000 -v "$PWD/models:/models" review-sentiment
kubectl apply -f deploy/k8s/deployment.yaml   # set model_uri in the ConfigMap first
```

The image holds code only; the model is mounted (locally) or synced from object storage by an init container (Kubernetes), so shipping a new model version is a config change, not a rebuild. CI builds the image, smoke-tests `/health`, validates the manifests with `kubeconform`, and pushes to GHCR on `main`.

## Monitoring

Labels for production reviews arrive late or never, so [`monitor.py`](src/travelsentiment/monitor.py) watches what's visible immediately and compares a batch against the test-set reference profile:

| Signal | Catches | Threshold |
|---|---|---|
| PSI of predicted p(positive) | Model or population shift | < 0.1 stable · 0.1–0.25 investigate · > 0.25 alert |
| PSI of review length | New channel, language, bot traffic | same |
| Negative-rate delta | Real service incident vs model drift | reviewed together with the above |

Sanity check: replaying only the negative test reviews (a simulated complaint spike) returns `alert` with prediction PSI 3.36, while the reference against itself returns `stable`.

## Project layout

```
src/travelsentiment/
  data.py       download, star→label mapping, cached stratified splits
  baseline.py   TF-IDF + logistic regression
  train.py      DistilBERT fine-tuning loop (CUDA / MPS / CPU), MLflow logging
  compare.py    test-set comparison table + ensemble
  predict.py    inference wrapper    api.py   FastAPI service
  monitor.py    PSI drift checks     tracking.py   optional MLflow integration
deploy/k8s/     Deployment, Service, HPA, ConfigMap
reports/        measured results (JSON + Markdown), monitoring reference profile
tests/          unit + API tests (stub model, no downloads)
```

## Data and model card

- **Data:** [TripAdvisor Hotel Reviews](https://huggingface.co/datasets/argilla/tripadvisor-hotel-reviews) (Alam et al.), 20,491 reviews, CC BY-NC 4.0. After dropping 3-star and duplicate reviews: 18,307. Non-commercial use only.
- **Intended use:** triage and ranking of English hotel reviews for human follow-up. Not for automated replies or decisions about staff.
- **Known limits:** trained on pre-processed text where most function words are stripped ("and" appears in 1% of reviews, "very" in 0.7%) while negations survive ("not" in 58%). Raw, fully grammatical reviews are slightly out of distribution. Sarcasm and mixed reviews (the dropped 3-star band) are weak spots. See [MODEL_CARD.md](MODEL_CARD.md).

## License

Code MIT. Built by [Lalit Swami](https://swamilalit.github.io) · [LinkedIn](https://www.linkedin.com/in/lalit-swami/)
