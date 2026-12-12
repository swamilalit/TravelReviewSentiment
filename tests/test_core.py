import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from travelsentiment import api
from travelsentiment.data import parse_stars, split, stars_to_label, to_frame
from travelsentiment.metrics import score
from travelsentiment.monitor import compare, profile, psi
from travelsentiment.predict import Prediction


def test_star_mapping_drops_neutral():
    assert [stars_to_label(s) for s in range(1, 6)] == [0, 0, None, 1, 1]
    assert parse_stars("[{'label': '4', 'score': 1.0}]") == 4


def test_to_frame_and_stratified_split():
    raw = pd.DataFrame(
        {
            "text": [f"review {i}" for i in range(200)],
            "prediction": [[{"label": str(1 + i % 5), "score": 1.0}] for i in range(200)],
        }
    )
    df = to_frame(raw)
    assert len(df) == 160 and set(df["label"]) == {0, 1}
    parts = split(df)
    assert sum(len(p) for p in parts.values()) == len(df)
    assert abs(parts["test"]["label"].mean() - df["label"].mean()) < 0.05


def test_score_perfect_and_keys():
    m = score([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert m["accuracy"] == 1.0 and m["negative_recall"] == 1.0 and m["roc_auc"] == 1.0


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    same = psi(rng.beta(5, 1, 5000), rng.beta(5, 1, 5000))
    shifted = psi(rng.beta(5, 1, 5000), rng.beta(1, 3, 5000))
    assert same < 0.1 < 0.25 < shifted


def test_monitor_flags_alert():
    texts = pd.Series(["good stay " * 20] * 300)
    ref = profile(texts, np.full(300, 0.9))
    cur = profile(pd.Series(["bad"] * 300), np.full(300, 0.1))
    assert compare(ref, cur)["status"] == "alert"


class StubPredictor:
    def predict(self, texts):
        return [Prediction("negative" if "dirty" in t else "positive", 0.5) for t in texts]


def test_api_predict_and_validation():
    api.app.dependency_overrides[api.get_predictor] = lambda: StubPredictor()
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/predict", json={"reviews": ["lovely", "dirty room"]})
    assert [p["label"] for p in r.json()["predictions"]] == ["positive", "negative"]
    assert client.post("/predict", json={"reviews": []}).status_code == 422
    api.app.dependency_overrides.clear()
