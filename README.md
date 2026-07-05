# Spot the Fake Photo

> **Take-Home Assessment** — Computer Vision & Machine Learning  
> **Goal:** Given one image, decide whether it is a **REAL photo** or a **photo of a screen** (a "recapture").  
> **Result: 97.8% cross-validated accuracy** — exceeds the 95% target.

---

## The Problem

People sometimes cheat in mobile apps by taking a photo of another screen — a phone or laptop showing a picture — instead of taking a real photo of the real thing. This classifier detects that behaviour automatically.

**Input:** A single image (any resolution, JPG/PNG)  
**Output:** A float score from `0.0` (definitely real) to `1.0` (definitely a screen recapture)

```bash
python predict.py photo.jpg
# stdout → 0.03
# stderr → [Authentic | confidence: 94%]
# stderr → [Latency: 165.2 ms predict, 1310.4 ms model load, 1475.6 ms total]
```

---

## Approach

### Why NOT deep learning?

*It prefers *"a small, fast, cheap solution."* A classical CV feature-extraction pipeline with Gradient Boosted Trees delivers:

- **$0 on-device cost** — on CPU, no GPU, no cloud API
- **Fully interpretable** — we can explain exactly which signal triggered detection


## Project Structure

```
SalesCodeAI/
├── image_data/
│   ├── real/               # real photos
│   └── screen_captured/    # screen recaptures
├── artifacts/
|   ├── model.pkl               # Trained model
│   └── training_results.json   # Full metrics from last training run
│
├── features.py             # Feature extraction
├── train.py                # Training pipeline + 5-fold CV + model export
├── predict.py              # CLI predictor  →  python predict.py image.jpg
├── evaluate.py             # Full dataset evaluation + latency report
│
├── main.py                 # FastAPI server for live web demo
├── demo.html               # Live demo UI (webcam + file upload)
├── requirements.txt        # Python dependencies
└── NOTES.md                # Approach, accuracy, latency, cost write-up
```

---

## Setup

### 1. Create & activate the virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```
---

## Usage

### Predict a single image

```bash
python predict.py image_data/real/1598944924156.jpg (image_path)
# 0.00   (Authentic | confidence: 100%)

python predict.py image_data/screen_captured/1598864199677.jpg (image_path)
# 1.00   (Screen Capture | confidence: 100%)
```

### Re-train the model

```bash
python train.py
```

This will:
1. Load all images from `image_data/real/` and `image_data/screen_captured/`
2. Extract features and run 5-fold stratified cross-validation
3. Print per-fold accuracy + confusion matrix + feature importances
4. Save the final model to `model.pkl` and metrics to `training_results.json`

### Run full evaluation

```bash
python evaluate.py
```

Runs the predictor on every image in the dataset and reports accuracy, AUC, latency stats (mean/median/P95/P99), and any misclassified images.

### Launch the live web demo

```bash
uvicorn main:app --reload --port 8000
# Open http://localhost:8000 in your browser
```

The demo supports:
- **Webcam mode** — start your camera and capture frames manually or on a 2-second auto-timer
- **Upload mode** — drag-and-drop or click to upload any image; click the result to re-upload
- Real-time **Fake Probability** gauge, verdict banner, confidence score, latency display, and scan history

---

## How It Works — Step by Step

```
Input image
    │
    ▼
Resize to 512px max dimension  (consistent + fast)
    │
    ├─► FFT (2D)        → high/mid freq ratios, spectral entropy, moiré peak
    ├─► Laplacian       → sharpness variance, local texture consistency, skewness
    ├─► Color / HSV     → dynamic range, saturation, color temperature, histogram entropy
    ├─► LBP             → uniformity ratio, entropy, mean, std
    ├─► Glare           → bright pixel ratio, largest bright blob, spatial distribution
    └─► Border          → darkness ratio, gradient, uniformity
    │
    ▼
26-dim feature vector
    │
    ▼
StandardScaler (fitted on training data)
    │
    ▼
GradientBoostingClassifier (200 trees, depth 4)
    │
    ▼
predict_proba[:, 1]  →  score ∈ [0, 1]
```

**Decision threshold:** 0.5. Scores below 0.5 → REAL; above 0.5 → SCREEN.

---

## API Reference (FastAPI)

When the demo server is running (`python demo_server.py`), the following endpoints are available:

### `GET /`
Serves the live demo HTML page.

### `POST /predict`
Predict from a base64-encoded image.

**Request:**
```json
{ "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..." }
```

**Response:**
```json
{
  "score": 0.0312,  #fake probability
  "label": "REAL",
  "confidence": 93.8,
  "latency_ms": 162.4
}
```

### `POST /predict-file`
Predict from a multipart file upload.

**Request:** `multipart/form-data` with a `file` field (JPG or PNG)

**Response:** Same JSON schema as `/predict`

---