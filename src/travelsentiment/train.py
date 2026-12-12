"""Fine-tune DistilBERT for review sentiment.

    python -m travelsentiment.train --epochs 2

Plain PyTorch loop: AdamW, linear warmup/decay, class-weighted loss (negatives are ~16% of
reviews), best checkpoint picked on validation macro-F1, then scored once on the test split.
Runs on CUDA, Apple MPS or CPU.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import LABELS, SEED, load_splits
from .metrics import score
from .tracking import log_metrics, run

ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "distilbert-base-uncased"


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(tokenizer, texts, labels, batch_size, max_len, shuffle):
    pairs = list(zip(texts, labels, strict=True))

    def collate(batch):
        enc = tokenizer(
            [t for t, _ in batch],
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([y for _, y in batch])
        return enc

    return DataLoader(pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_proba(model, loader, dev) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(dev) for k, v in batch.items() if k != "labels"}
        out.append(torch.softmax(model(**batch).logits, -1)[:, 1].float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "distilbert-tripadvisor")
    args = ap.parse_args()

    seed_everything()
    dev = device()
    s = load_splits()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
    ).to(dev)

    train_dl = batches(
        tok,
        s["train"]["text"].tolist(),
        s["train"]["label"].tolist(),
        args.batch_size,
        args.max_len,
        shuffle=True,
    )
    val_dl = batches(
        tok, s["val"]["text"].tolist(), s["val"]["label"].tolist(), 64, args.max_len, shuffle=False
    )
    test_dl = batches(
        tok,
        s["test"]["text"].tolist(),
        s["test"]["label"].tolist(),
        64,
        args.max_len,
        shuffle=False,
    )

    counts = np.bincount(s["train"]["label"], minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    history, t0 = [], time.perf_counter()
    params = {k: v for k, v in vars(args).items() if k != "out"} | {"base_model": BASE_MODEL}
    with run("distilbert", params) as tracker:
        _train(model, tok, train_dl, val_dl, loss_fn, opt, sched, s, dev, args, tracker, history)
        best = max(h["macro_f1"] for h in history)
        log_metrics(tracker, {"best_val_macro_f1": best})
    train_s = time.perf_counter() - t0
    _finish(args, dev, s, test_dl, train_s, history)


def _train(model, tok, train_dl, val_dl, loss_fn, opt, sched, s, dev, args, tracker, history):
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_dl, 1):
            batch = {k: v.to(dev) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if step % 100 == 0:
                print(
                    f"epoch {epoch} step {step}/{len(train_dl)} loss {running / step:.4f}",
                    flush=True,
                )
        val = score(s["val"]["label"], predict_proba(model, val_dl, dev))
        history.append({"epoch": epoch, "train_loss": round(running / len(train_dl), 4), **val})
        print(f"epoch {epoch} val {val}", flush=True)
        log_metrics(tracker, {f"val_{k}": v for k, v in history[-1].items()}, step=epoch)
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)


def _finish(args, dev, s, test_dl, train_s, history):
    model = AutoModelForSequenceClassification.from_pretrained(args.out).to(dev)
    t0 = time.perf_counter()
    p = predict_proba(model, test_dl, dev)
    ms = (time.perf_counter() - t0) * 1000 / len(s["test"])
    result = {
        "model": "DistilBERT (fine-tuned)",
        **score(s["test"]["label"], p),
        "train_seconds": round(train_s, 1),
        f"ms_per_review_{dev.type}": round(ms, 3),
        "n_test": len(s["test"]),
        "device": dev.type,
        "epochs": args.epochs,
        "lr": args.lr,
        "max_len": args.max_len,
        "history": history,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "distilbert.json").write_text(json.dumps(result, indent=2))
    np.save(ROOT / "reports" / "distilbert_test_proba.npy", p)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
