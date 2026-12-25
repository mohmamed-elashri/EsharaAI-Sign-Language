"""
EsharaAI — Real-Time Arabic & Egyptian Sign Language Recognition API.

Serves a PyTorch SignResMLP trained on 253K MediaPipe hand landmarks (32 classes)
with sub-millisecond CPU inference, batch prediction, held-out test metrics,
and an interactive bilingual Live Webcam Studio.
"""

from __future__ import annotations
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from features import HAND_CONNECTIONS, extract_features_batch, extract_features_single
from model import SignResMLP

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"

app = FastAPI(
    title="EsharaAI | Arabic & Egyptian Sign Language Recognition API",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def load_bundle():
    ckpt_path = ARTIFACTS / "eshara_model.pt"
    if not ckpt_path.exists():
        raise RuntimeError("Model checkpoint not found. Run `python train.py` first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SignResMLP(
        in_dim=int(ckpt["in_dim"]),
        num_classes=int(ckpt["num_classes"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    classes = json.loads((ARTIFACTS / "classes.json").read_text(encoding="utf-8"))
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    return model, mean, std, classes, metrics


class PredictRequest(BaseModel):
    landmarks: list[list[float]] = Field(..., min_length=21, max_length=21)
    handedness: Literal["Right", "Left"] = "Right"
    top_k: int = Field(default=3, ge=1, le=5)


class BatchPredictRequest(BaseModel):
    frames: list[PredictRequest] = Field(..., min_length=1, max_length=128)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    model, _, _, classes, metrics = load_bundle()
    return {
        "status": "ok",
        "model": "SignResMLP",
        "num_classes": len(classes),
        "params": int(sum(p.numel() for p in model.parameters())),
        "test_accuracy": metrics["test"]["accuracy"],
        "test_macro_f1": metrics["test"]["macro_f1"],
    }


@app.get("/classes")
def get_classes():
    _, _, _, classes, _ = load_bundle()
    return {"classes": classes, "connections": HAND_CONNECTIONS}


@app.get("/metrics")
def get_metrics():
    _, _, _, _, metrics = load_bundle()
    return metrics


@app.get("/samples")
def get_samples():
    p = ARTIFACTS / "sample_landmarks.json"
    if not p.exists():
        raise HTTPException(404, "Sample landmarks file not found")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/predict")
def predict(req: PredictRequest):
    if any(len(pt) != 3 for pt in req.landmarks):
        raise HTTPException(422, "Each of the 21 landmarks must have exactly 3 coordinates [x, y, z]")
    t0 = time.perf_counter()
    model, mean, std, classes, _ = load_bundle()
    feat = extract_features_single(req.landmarks, handedness=req.handedness)
    x = torch.from_numpy(((feat - mean) / std)[None, :]).float()
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=-1)[0].numpy()
    top_idx = np.argsort(probs)[::-1][: req.top_k]
    preds = [
        {
            "id": int(i),
            "ar": classes[int(i)]["ar"],
            "en": classes[int(i)]["en"],
            "confidence": round(float(probs[int(i)]), 4),
        }
        for i in top_idx
    ]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"prediction": preds[0], "top_k": preds, "latency_ms": latency_ms}


@app.post("/predict/batch")
def predict_batch(req: BatchPredictRequest):
    t0 = time.perf_counter()
    model, mean, std, classes, _ = load_bundle()
    coords = np.array([f.landmarks for f in req.frames], dtype=np.float32)
    mirror = np.array([f.handedness == "Left" for f in req.frames], dtype=bool)
    feats = extract_features_batch(coords, mirror_mask=mirror)
    x = torch.from_numpy((feats - mean) / std).float()
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=-1).numpy()
    out = []
    for row in probs:
        i = int(np.argmax(row))
        out.append(
            {
                "id": i,
                "ar": classes[i]["ar"],
                "en": classes[i]["en"],
                "confidence": round(float(row[i]), 4),
            }
        )
    return {
        "predictions": out,
        "count": len(out),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
