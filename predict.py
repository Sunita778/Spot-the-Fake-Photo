"""
predict.py — One-line recapture detector.

Usage:
    python predict.py <image_path>
    
    Output: a single float from 0 to 1
        0 = real photo
        1 = photo of a screen (recapture)

Example:
    python predict.py photo.jpg
    0.93

Latency and model info are printed to stderr so stdout is clean.
"""

import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import joblib

from features import extract_features


def load_model(model_path=None):
    """Load the trained model from disk.
    
    Args:
        model_path: Path to model.pkl. If None, looks next to this script.
    
    Returns:
        model_data: Dict with 'model', 'scaler', 'feature_names'
    """
    if model_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'artifacts', 'model.pkl')
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}", file=sys.stderr)
        print("Run train.py first to train the model.", file=sys.stderr)
        sys.exit(1)
    
    return joblib.load(model_path)


def predict(image_path, model_data=None):
    """Predict whether an image is real or a screen recapture.
    
    Args:
        image_path: Path to the image file.
        model_data: Pre-loaded model data dict. If None, loads from disk.
    
    Returns:
        float: Score from 0 (real) to 1 (screen recapture).
    """
    if model_data is None:
        model_data = load_model()
    
    model = model_data['model']
    scaler = model_data['scaler']
    
    # Extract features
    features = extract_features(image_path)
    
    # Handle any NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
    
    # Scale and predict
    features_scaled = scaler.transform(features.reshape(1, -1))
    probability = model.predict_proba(features_scaled)[0, 1]
    
    return float(probability)


def main():
    """CLI entry point."""
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        print("  Output: float 0-1 (0=real, 1=screen)", file=sys.stderr)
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"ERROR: File not found: {image_path}", file=sys.stderr)
        sys.exit(1)
    
    # Load model
    start_load = time.perf_counter()
    model_data = load_model()
    load_time = (time.perf_counter() - start_load) * 1000
    
    # Predict
    start_predict = time.perf_counter()
    score = predict(image_path, model_data)
    predict_time = (time.perf_counter() - start_predict) * 1000
    
    total_time = load_time + predict_time
    
    # Output: score to stdout, metadata to stderr
    print(f"{score:.2f}")
    
    label = "SCREEN (recapture)" if score > 0.5 else "REAL photo"
    print(f"[{label} | confidence: {abs(score - 0.5) * 200:.0f}%]", file=sys.stderr)
    print(f"[Latency: {predict_time:.1f} ms predict, "
          f"{load_time:.1f} ms model load, "
          f"{total_time:.1f} ms total]", file=sys.stderr)


if __name__ == '__main__':
    main()
