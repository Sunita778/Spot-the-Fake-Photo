"""
evaluate.py — Full evaluation of the recapture detector on the dataset.

Runs predict.py on every image in the dataset, reports:
  - Accuracy, precision, recall, F1
  - Confusion matrix
  - Average latency per image
  - Misclassified images (for debugging)

Usage:
    python evaluate.py
    python evaluate.py --data-dir path/to/image_data
"""

import os
import sys
import time
import glob
import argparse
import warnings
import numpy as np

warnings.filterwarnings('ignore')

from features import extract_features
from predict import load_model, predict
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)


def main():
    parser = argparse.ArgumentParser(description='Evaluate recapture detector')
    parser.add_argument('--data-dir', default='image_data',
                        help='Directory with real/ and screen_captured/ folders')
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, args.data_dir)
    
    # Collect image paths
    real_dir = os.path.join(data_dir, 'real')
    screen_dir = os.path.join(data_dir, 'screen_captured')
    
    real_paths = sorted(glob.glob(os.path.join(real_dir, '*.jpg')))
    screen_paths = sorted(glob.glob(os.path.join(screen_dir, '*.jpg')))
    
    for ext in ['*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
        real_paths.extend(sorted(glob.glob(os.path.join(real_dir, ext))))
        screen_paths.extend(sorted(glob.glob(os.path.join(screen_dir, ext))))
    
    all_paths = real_paths + screen_paths
    y_true = [0] * len(real_paths) + [1] * len(screen_paths)
    
    print(f"{'='*60}")
    print(f"  RECAPTURE DETECTOR — Full Evaluation")
    print(f"{'='*60}")
    print(f"  Real images:   {len(real_paths)}")
    print(f"  Screen images: {len(screen_paths)}")
    print(f"  Total:         {len(all_paths)}")
    print()
    
    # Load model once
    model_data = load_model()
    
    y_scores = []
    latencies = []
    misclassified = []
    errors = []
    
    for i, (path, true_label) in enumerate(zip(all_paths, y_true)):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Processing {i + 1}/{len(all_paths)}...")
        
        try:
            start = time.perf_counter()
            score = predict(path, model_data)
            elapsed = (time.perf_counter() - start) * 1000
            
            y_scores.append(score)
            latencies.append(elapsed)
            
            pred_label = 1 if score > 0.5 else 0
            if pred_label != true_label:
                misclassified.append({
                    'path': path,
                    'true': 'REAL' if true_label == 0 else 'SCREEN',
                    'pred': 'REAL' if pred_label == 0 else 'SCREEN',
                    'score': score,
                })
        except Exception as e:
            errors.append((path, str(e)))
            y_scores.append(0.5)
            latencies.append(0)
    
    y_pred = [1 if s > 0.5 else 0 for s in y_scores]
    
    # Metrics
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_scores)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"\n  Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"  AUC:      {auc:.4f}")
    passed = "PASSED" if acc >= 0.95 else "BELOW TARGET"
    print(f"  {passed} (target: 95%)")
    
    print(f"\n{classification_report(y_true, y_pred, target_names=['REAL (0)', 'SCREEN (1)'])}")
    
    print("  Confusion Matrix:")
    print(f"                    Predicted REAL  Predicted SCREEN")
    print(f"    Actual REAL     {cm[0][0]:>14}  {cm[0][1]:>16}")
    print(f"    Actual SCREEN   {cm[1][0]:>14}  {cm[1][1]:>16}")
    
    # Latency stats
    lat = np.array(latencies)
    print(f"\n  Latency (per image):")
    print(f"    Mean:   {np.mean(lat):.1f} ms")
    print(f"    Median: {np.median(lat):.1f} ms")
    print(f"    P95:    {np.percentile(lat, 95):.1f} ms")
    print(f"    P99:    {np.percentile(lat, 99):.1f} ms")
    print(f"    Total:  {np.sum(lat)/1000:.1f} s for {len(all_paths)} images")
    
    # Misclassified images
    if misclassified:
        print(f"\n  Misclassified ({len(misclassified)} images):")
        for m in misclassified:
            print(f"    {os.path.basename(m['path'])} — "
                  f"true: {m['true']}, pred: {m['pred']}, score: {m['score']:.3f}")
    else:
        print(f"\n  No misclassified images! Perfect accuracy.")
    
    if errors:
        print(f"\n  Errors ({len(errors)} images):")
        for path, err in errors:
            print(f"    {os.path.basename(path)}: {err}")
    
    print(f"\n{'='*60}")


if __name__ == '__main__':
    main()
