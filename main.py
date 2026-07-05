"""
demo_server.py — FastAPI server for the live web demo.

Serves the demo.html page and provides an API endpoint for
real-time recapture detection from webcam frames.

Usage:
    python demo_server.py
    (then open http://localhost:5000 in your browser)
"""

import os
import sys
import base64
import time
import warnings
from typing import Dict

warnings.filterwarnings('ignore')

import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

from predict import load_model
from features import extract_features

app = FastAPI(title="Recapture Detector Demo API")

# Pre-load model at startup for fast inference
print("Loading model...", file=sys.stderr)
MODEL_DATA = load_model()
print("Model loaded successfully.", file=sys.stderr)


class PredictRequest(BaseModel):
    image: str


@app.get("/")
def index():
    """Serve the demo HTML page."""
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo.html')
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="demo.html not found")
    return FileResponse(html_path)


@app.post("/predict")
def predict_endpoint(request_data: PredictRequest) -> Dict:
    """Predict recapture from a base64-encoded image.
    
    Accepts JSON: { "image": "data:image/jpeg;base64,..." }
    Returns JSON: { "score": 0.93, "label": "SCREEN", "confidence": 86.0, "latency_ms": 23.4 }
    """
    try:
        # Decode base64 image
        image_data = request_data.image
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")
        
        # Run prediction
        start = time.perf_counter()
        features = extract_features(img)
        features = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
        features_scaled = MODEL_DATA['scaler'].transform(features.reshape(1, -1))
        score = float(MODEL_DATA['model'].predict_proba(features_scaled)[0, 1])
        latency = (time.perf_counter() - start) * 1000
        
        label = "SCREEN" if score > 0.5 else "REAL"
        confidence = abs(score - 0.5) * 200
        
        return {
            'score': round(score, 4),
            'label': label,
            'confidence': round(confidence, 1),
            'latency_ms': round(latency, 1),
        }
    
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-file")
async def predict_file_endpoint(file: UploadFile = File(...)) -> Dict:
    """Predict recapture from an uploaded file.
    
    Accepts file multipart/form-data.
    Returns JSON: { "score": 0.93, "label": "SCREEN", "confidence": 86.0, "latency_ms": 23.4 }
    """
    try:
        img_bytes = await file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")
        
        start = time.perf_counter()
        features = extract_features(img)
        features = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
        features_scaled = MODEL_DATA['scaler'].transform(features.reshape(1, -1))
        score = float(MODEL_DATA['model'].predict_proba(features_scaled)[0, 1])
        latency = (time.perf_counter() - start) * 1000
        
        label = "SCREEN" if score > 0.5 else "REAL"
        confidence = abs(score - 0.5) * 200
        
        return {
            'score': round(score, 4),
            'label': label,
            'confidence': round(confidence, 1),
            'latency_ms': round(latency, 1),
        }
    
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == '__main__':
    print("\n  * Recapture Detector FastAPI Server")
    print("  * Open http://localhost:8000 in your browser\n")
    uvicorn.run(app, host='0.0.0.0', port=8000)
