"""Load the TripAdvisor hotel reviews (20,491 reviews, 1-5 stars) and make fixed splits.

Labels: 1-2 stars -> negative (0), 4-5 stars -> positive (1). 3-star reviews are mixed by
nature and are dropped from training and test; `predict` still scores them at inference.
Splits are stratified 80/10/10 with a fixed seed and cached to data/*.parquet, so every model
in this repo is scored on the same test set.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATASET = "argilla/tripadvisor-hotel-reviews"
SEED = 42
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LABELS = ["negative", "positive"]


def stars_to_label(stars: int) -> int | None:
    if stars <= 2:
        return 0
    if stars >= 4:
        return 1
    return None


def parse_stars(prediction) -> int:
    """The dataset stores the rating as prediction=[{'label': '4', 'score': 1.0}]."""
    if isinstance(prediction, str):
        prediction = ast.literal_eval(prediction)
    return int(prediction[0]["label"])


def to_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(
        {"text": raw["text"].str.strip(), "stars": raw["prediction"].map(parse_stars)}
    )
    df["label"] = df["stars"].map(stars_to_label)
    df = df.dropna(subset=["label"]).drop_duplicates("text")
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)
    return {"train": train, "val": val, "test": test}


def load_splits(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    paths = {s: data_dir / f"{s}.parquet" for s in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()):
        return {s: pd.read_parquet(p) for s, p in paths.items()}
    from datasets import load_dataset

    raw = load_dataset(DATASET, split="train").to_pandas()
    splits = split(to_frame(raw))
    data_dir.mkdir(parents=True, exist_ok=True)
    for s, frame in splits.items():
        frame.to_parquet(paths[s], index=False)
    return splits
