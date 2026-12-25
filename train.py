"""
Train and evaluate SignResMLP on the Hugging Face Arabic Sign Language
Landmarks dataset (253,663 samples across 4 sources, 32 classes).

Saves:
  - artifacts/eshara_model.pt      (PyTorch weights + feature normalization stats)
  - artifacts/classes.json         (32 Arabic/English class mappings)
  - artifacts/metrics.json         (Full held-out test metrics & per-source/per-class scores)
  - artifacts/sample_landmarks.json (1 real held-out test sample per class for interactive demo)
"""

from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from features import FEATURE_DIM, extract_features_batch
from model import SignResMLP

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "train.parquet"
ARTIFACTS = ROOT / "artifacts"


def load_dataset():
    print(f"Loading {DATA_PATH} ...", flush=True)
    df = pd.read_parquet(DATA_PATH)
    # Build canonical 32-class metadata
    cls_df = (
        df[["class_id", "label_ar", "label_en"]]
        .drop_duplicates("class_id")
        .sort_values("class_id")
    )
    classes = [
        {"id": int(r.class_id), "ar": str(r.label_ar), "en": str(r.label_en)}
        for r in cls_df.itertuples(index=False)
    ]

    # Stack raw 63-float primary hand landmarks
    raw_lm = np.stack([x[:63] for x in df["landmarks"].to_numpy()], axis=0).astype(np.float32)
    is_left = np.array(
        [len(h) > 0 and str(h[0]).strip().lower() == "left" for h in df["handedness"].to_numpy()],
        dtype=bool,
    )
    X = extract_features_batch(raw_lm, mirror_mask=is_left)
    y = df["class_id"].to_numpy(dtype=np.int64)
    splits = df["split"].to_numpy()
    sources = df["source"].to_numpy()
    return X, y, raw_lm, is_left, splits, sources, classes


def train():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    X, y, raw_lm, is_left, splits, sources, classes = load_dataset()
    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"

    # Standardize features using training split only
    mean = X[tr].mean(axis=0, keepdims=True)
    std = np.maximum(X[tr].std(axis=0, keepdims=True), 1e-5)
    X_norm = ((X - mean) / std).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} | train={tr.sum():,} val={va.sum():,} test={te.sum():,}", flush=True)

    train_ds = TensorDataset(torch.from_numpy(X_norm[tr]), torch.from_numpy(y[tr]))
    val_ds = TensorDataset(torch.from_numpy(X_norm[va]), torch.from_numpy(y[va]))
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    model = SignResMLP(in_dim=FEATURE_DIM, num_classes=len(classes), hidden_dim=256, dropout=0.2).to(device)
    epochs = 22
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            # Subtle landmark jitter augmentation for robustness to webcam noise
            bx = bx + torch.randn_like(bx) * 0.04
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(by)
        scheduler.step()

        model.eval()
        val_preds = []
        with torch.inference_mode():
            for bx, _ in val_loader:
                val_preds.append(model(bx.to(device)).argmax(dim=-1).cpu().numpy())
        val_preds = np.concatenate(val_preds)
        val_acc = float(accuracy_score(y[va], val_preds))
        val_f1 = float(f1_score(y[va], val_preds, average="macro"))
        train_loss = total_loss / int(tr.sum())
        history.append(
            {"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)}
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Evaluate best checkpoint on held-out test split
    model.load_state_dict(best_state)
    model.eval()
    test_logits = []
    with torch.inference_mode():
        for i in range(0, int(te.sum()), 1024):
            bx = torch.from_numpy(X_norm[te][i : i + 1024]).to(device)
            test_logits.append(model(bx).cpu().numpy())
    test_logits = np.concatenate(test_logits, axis=0)
    test_preds = test_logits.argmax(axis=-1)
    y_test = y[te]
    top3_idx = np.argsort(test_logits, axis=-1)[:, -3:]
    top3_acc = float(np.mean([y_test[i] in top3_idx[i] for i in range(len(y_test))]))

    test_acc = float(accuracy_score(y_test, test_preds))
    test_macro_f1 = float(f1_score(y_test, test_preds, average="macro"))
    test_weighted_f1 = float(f1_score(y_test, test_preds, average="weighted"))

    # Per-source test accuracy
    src_test = sources[te]
    per_source = {}
    for s in sorted(set(src_test)):
        m = src_test == s
        per_source[str(s)] = {
            "n": int(m.sum()),
            "accuracy": round(float(accuracy_score(y_test[m], test_preds[m])), 4),
            "macro_f1": round(float(f1_score(y_test[m], test_preds[m], average="macro")), 4),
        }

    # Per-class report
    rep = classification_report(y_test, test_preds, output_dict=True, zero_division=0)
    per_class = []
    for c in classes:
        r = rep[str(c["id"])]
        per_class.append(
            {
                "id": c["id"],
                "ar": c["ar"],
                "en": c["en"],
                "support": int(r["support"]),
                "precision": round(float(r["precision"]), 4),
                "recall": round(float(r["recall"]), 4),
                "f1": round(float(r["f1-score"]), 4),
            }
        )

    # Top-10 most common confusions on test set
    cm = confusion_matrix(y_test, test_preds)
    np.fill_diagonal(cm, 0)
    flat_idx = np.argsort(cm.ravel())[::-1][:10]
    top_confusions = []
    for idx in flat_idx:
        i, j = divmod(int(idx), len(classes))
        cnt = int(cm[i, j])
        if cnt > 0:
            top_confusions.append(
                {
                    "true_ar": classes[i]["ar"],
                    "true_en": classes[i]["en"],
                    "pred_ar": classes[j]["ar"],
                    "pred_en": classes[j]["en"],
                    "count": cnt,
                }
            )

    # Save PyTorch checkpoint (compact <1 MB)
    torch.save(
        {
            "state_dict": best_state,
            "mean": mean.squeeze(0),
            "std": std.squeeze(0),
            "in_dim": FEATURE_DIM,
            "num_classes": len(classes),
            "hidden_dim": 256,
        },
        ARTIFACTS / "eshara_model.pt",
    )

    # Save classes & metrics
    (ARTIFACTS / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = {
        "dataset": "eng7mi/arabic-sign-language-landmarks-dataset (CC-BY-SA-4.0)",
        "splits": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "num_classes": len(classes),
        "feature_dim": FEATURE_DIM,
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_val_macro_f1": round(best_val_f1, 4),
        "test": {
            "accuracy": round(test_acc, 4),
            "macro_f1": round(test_macro_f1, 4),
            "weighted_f1": round(test_weighted_f1, 4),
            "top3_accuracy": round(top3_acc, 4),
        },
        "per_source": per_source,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "history": history,
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save 1 real correctly-predicted held-out test sample per class for interactive no-webcam studio mode
    raw_test = raw_lm[te]
    left_test = is_left[te]
    samples = []
    for c in classes:
        cid = c["id"]
        cand = np.where((y_test == cid) & (test_preds == cid))[0]
        if len(cand) == 0:
            cand = np.where(y_test == cid)[0]
        pick = int(cand[0])
        pts = raw_test[pick].reshape(21, 3)
        samples.append(
            {
                "id": cid,
                "ar": c["ar"],
                "en": c["en"],
                "handedness": "Left" if bool(left_test[pick]) else "Right",
                "landmarks": [[round(float(v), 5) for v in pt] for pt in pts],
            }
        )
    (ARTIFACTS / "sample_landmarks.json").write_text(
        json.dumps(samples, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\nDONE in {time.time()-t0:.1f}s | Test Acc={test_acc:.4f} | Macro-F1={test_macro_f1:.4f} | Top-3={top3_acc:.4f}",
        flush=True,
    )
    print("Per-source:", json.dumps(per_source))


if __name__ == "__main__":
    train()
