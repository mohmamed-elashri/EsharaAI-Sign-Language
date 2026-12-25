# EsharaAI — Arabic & Egyptian Sign Language Recognition

[![CI](https://github.com/mohmamed-elashri/EsharaAI-Sign-Language/actions/workflows/ci.yml/badge.svg)](https://github.com/mohmamed-elashri/EsharaAI-Sign-Language/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**EsharaAI** is a real-time **32-class Arabic & Egyptian Sign Language Recognition** system powered by **MediaPipe 3D Hand Landmarks**, geometric feature engineering, a lightweight **PyTorch Residual MLP (`SignResMLP`)**, and a bilingual (**Arabic RTL / English LTR**) live webcam studio with Arabic speech synthesis (`ar-EG`).

Instead of fragile raw-pixel CNNs that break under new backgrounds or lighting, EsharaAI converts 21 3D hand keypoints into an **88-dimensional translation-, scale-, and handedness-invariant geometric representation** (wrist-centered coordinates + 15 inter-joint finger curl cosines + 10 fingertip pairwise distances). The trained model achieves **98.78% Top-1 Accuracy (98.79% Macro-F1, 99.74% Top-3 Accuracy)** on **25,347 unseen official test samples** across 4 combined Arabic Sign Language datasets, while weighing **~1.2 MB** and running in **< 1 ms on CPU**.

---

## Live Demo

![EsharaAI Bilingual Sign Language Studio Demo](assets/eshara-demo.gif)

🎥 **[Watch / Download Full 720p HD Demo Video (MP4)](assets/eshara-demo.mp4)** — demonstrates real-time 21-point 3D hand-skeleton classification, spelling **"سلام"** in the Arabic Word Builder, held-out test benchmarks across 4 datasets, and live English LTR switching.

---

## System Architecture

```mermaid
flowchart TD
    A["Live Webcam (MediaPipe Hands JS)<br/>or 32-Sign Test Deck"] --> B["21 × 3D Hand Landmarks<br/>(x, y, z + handedness)"]
    B --> C["features.py (88-dim)<br/>Wrist-Center + Palm-Scale +<br/>Left/Right Mirror + 15 Angles + 10 Distances"]
    C --> D["SignResMLP (PyTorch)<br/>88 → 256 → 2×ResBlock → 128 → 32"]
    D --> E["FastAPI (/predict, /predict/batch)<br/>Sub-ms CPU Inference"]
    E --> F["Bilingual Studio UI<br/>Top-3 Confidence + Arabic Word Builder + TTS (ar-EG)"]
```

---

## Real Held-Out Test Benchmarks

Trained on the official splits of [`eng7mi/arabic-sign-language-landmarks-dataset`](https://huggingface.co/datasets/eng7mi/arabic-sign-language-landmarks-dataset) (**CC-BY-SA-4.0**, 253,663 samples across 4 sources, 0 nulls):
- **Train:** `202,957` samples | **Validation:** `25,359` samples | **Held-Out Test:** `25,347` samples

### Overall Held-Out Test Performance (`n = 25,347`)

| Metric | Score |
| --- | ---: |
| **Top-1 Accuracy** | **98.78%** |
| **Macro-F1 (32 classes)** | **98.79%** |
| **Weighted-F1** | **98.78%** |
| **Top-3 Accuracy** | **99.74%** |

### Cross-Source Generalization (Held-Out Test Split)

| Dataset Source | Test Samples | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| **ASLAD** | 18,162 | 99.52% | 99.53% |
| **AASL** | 740 | 97.97% | 94.73% |
| **ArASL** | 5,098 | 96.88% | 96.88% |
| **ArSL21L** | 1,347 | 96.51% | 96.51% |

> **Limitations & Honest Scope:** This model classifies **32 static Arabic fingerspelling signs** (letters + `ال`, `لا`, `ة`, `ى`) from single-hand 3D landmarks. Dynamic multi-frame Egyptian Sign Language words/phrases require temporal sequence modeling (e.g., BiGRU / Transformer over 30-frame windows) and are planned as v2. See `artifacts/metrics.json` for complete per-class precision/recall/F1 and top confusion pairs.

---

## Quick Start

The trained PyTorch checkpoint (`artifacts/eshara_model.pt`, ~1.2 MB) and 32 real held-out test samples are included in this repository so you can run the studio immediately:

```bash
git clone https://github.com/mohmamed-elashri/EsharaAI-Sign-Language.git
cd EsharaAI-Sign-Language
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8775
```

Open **http://127.0.0.1:8775** in your browser:
- **No webcam?** Click any of the **32 Arabic sign buttons** to render its real held-out test hand skeleton and run live PyTorch inference.
- **Have a webcam?** Click **Start Live Webcam** (`تشغيل الكاميرا الحية`) for real-time 21-point hand tracking, word building, and Egyptian Arabic speech (`ar-EG`).

### Docker

```bash
docker build -t eshara-ai .
docker run --rm -p 127.0.0.1:8775:8775 eshara-ai
```

### Run Tests

```bash
python -m unittest discover -s tests -v
```

### Retrain From Scratch

Download `data/train.parquet` from [`eng7mi/arabic-sign-language-landmarks-dataset`](https://huggingface.co/datasets/eng7mi/arabic-sign-language-landmarks-dataset) and run:

```bash
python train.py
```

---

## API Reference

Interactive Swagger docs are served at `/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Bilingual Arabic RTL / English LTR Live Webcam Studio |
| `GET` | `/health` | Model status, parameter count, and held-out test accuracy |
| `POST` | `/predict` | Classify a single 21×3 hand landmark frame (`top_k`, latency in `ms`) |
| `POST` | `/predict/batch` | Classify up to 128 hand landmark frames in one request |
| `GET` | `/classes` | 32 Arabic/English sign labels + 21-point hand skeleton edges |
| `GET` | `/metrics` | Full held-out test evaluation report (`per_source`, `per_class`, `top_confusions`) |
| `GET` | `/samples` | 32 real held-out test hand skeletons (one per class) |

---

## Repository Structure

```text
EsharaAI-Sign-Language/
├── features.py              # 88-dim geometric hand-landmark feature extractor (invariant to shift/scale/handedness)
├── model.py                 # PyTorch SignResMLP architecture (~315K params)
├── train.py                 # Full reproducible training & held-out test evaluation pipeline
├── app.py                   # FastAPI real-time inference server
├── static/index.html        # Bilingual Live Webcam Studio + 32-Sign Interactive Deck + TTS
├── artifacts/
│   ├── eshara_model.pt      # Trained PyTorch weights + normalization stats
│   ├── classes.json         # 32 Arabic/English class labels
│   ├── metrics.json         # Complete held-out test metrics & confusion pairs
│   └── sample_landmarks.json# 32 real held-out test samples for no-webcam demo
├── tests/test_app.py        # Feature invariance + FastAPI endpoint tests
├── Dockerfile               # Lightweight CPU serving image
└── .github/workflows/ci.yml # GitHub Actions CI pipeline
```

## License & Attribution

- Code released under the [MIT License](LICENSE).
- Landmark dataset: [`eng7mi/arabic-sign-language-landmarks-dataset`](https://huggingface.co/datasets/eng7mi/arabic-sign-language-landmarks-dataset) (`CC-BY-SA-4.0`).
