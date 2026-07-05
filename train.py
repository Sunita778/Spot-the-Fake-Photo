"""
train.py — Training pipeline for the recapture detector.

Loads images from image_data/real/ and image_data/screen_captured/,
extracts features, trains a GradientBoostingClassifier with stratified
5-fold cross-validation, and saves the trained model to model.pkl.

Usage:
    python train.py
    (or via venv: .venv/Scripts/python.exe train.py)
"""

import os
import sys
import time
import glob
import json
import warnings
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
import joblib

from features import extract_features, FEATURE_NAMES

warnings.filterwarnings('ignore')


def load_dataset(data_dir='image_data'):
    """Load all images and extract features.
    
    Args:
        data_dir: Root directory containing real/ and screen_captured/ folders.
    
    Returns:
        X: np.ndarray of shape (n_samples, n_features)
        y: np.ndarray of shape (n_samples,) — 0=real, 1=screen
        paths: list of file paths
    """
    real_dir = os.path.join(data_dir, 'real')
    screen_dir = os.path.join(data_dir, 'screen_captured')
    
    # Collect image paths
    real_paths = sorted(glob.glob(os.path.join(real_dir, '*.jpg')))
    screen_paths = sorted(glob.glob(os.path.join(screen_dir, '*.jpg')))
    
    # Also check for .png and .jpeg
    for ext in ['*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG']:
        real_paths.extend(sorted(glob.glob(os.path.join(real_dir, ext))))
        screen_paths.extend(sorted(glob.glob(os.path.join(screen_dir, ext))))
    
    print(f"Found {len(real_paths)} real images and {len(screen_paths)} screen images")
    
    all_paths = real_paths + screen_paths
    labels = [0] * len(real_paths) + [1] * len(screen_paths)
    
    features_list = []
    valid_labels = []
    valid_paths = []
    errors = []
    
    total = len(all_paths)
    for i, (path, label) in enumerate(zip(all_paths, labels)):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  Processing {i + 1}/{total}: {os.path.basename(path)}...")
        try:
            feat = extract_features(path)
            # Check for NaN or Inf
            if np.any(np.isnan(feat)) or np.any(np.isinf(feat)):
                feat = np.nan_to_num(feat, nan=0.0, posinf=10.0, neginf=-10.0)
            features_list.append(feat)
            valid_labels.append(label)
            valid_paths.append(path)
        except Exception as e:
            errors.append((path, str(e)))
            print(f"  WARNING: Failed to process {path}: {e}")
    
    if errors:
        print(f"\n  {len(errors)} images failed to process")
    
    X = np.array(features_list)
    y = np.array(valid_labels)
    
    return X, y, valid_paths


def train_and_evaluate(X, y, n_splits=5):
    """Train with stratified k-fold CV and report metrics.
    
    Args:
        X: Feature matrix
        y: Labels
        n_splits: Number of CV folds
    
    Returns:
        model: Trained GradientBoostingClassifier (on full data)
        scaler: Fitted StandardScaler
        results: Dict with metrics
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    fold_accuracies = []
    fold_aucs = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    
    print(f"\n{'='*60}")
    print(f"Stratified {n_splits}-Fold Cross-Validation")
    print(f"{'='*60}")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Scale features
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        
        # Train Gradient Boosting
        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            min_samples_leaf=5,
            min_samples_split=10,
            random_state=42 + fold,
        )
        model.fit(X_train_s, y_train)
        
        # Evaluate
        y_pred = model.predict(X_val_s)
        y_prob = model.predict_proba(X_val_s)[:, 1]
        
        acc = accuracy_score(y_val, y_pred)
        try:
            auc = roc_auc_score(y_val, y_prob)
        except ValueError:
            auc = 0.0
        
        fold_accuracies.append(acc)
        fold_aucs.append(auc)
        all_y_true.extend(y_val.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_y_prob.extend(y_prob.tolist())
        
        print(f"  Fold {fold + 1}: Accuracy = {acc:.4f}, AUC = {auc:.4f}")
    
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_auc = np.mean(fold_aucs)
    
    print(f"\n{'='*60}")
    print(f"Overall CV Results:")
    print(f"  Accuracy: {mean_acc:.4f} +/- {std_acc:.4f}")
    print(f"  AUC:      {mean_auc:.4f}")
    print(f"{'='*60}")
    
    # Classification report from aggregated predictions
    print("\nClassification Report (aggregated across all folds):")
    print(classification_report(all_y_true, all_y_pred,
                                target_names=['REAL (0)', 'SCREEN (1)']))
    
    # Confusion matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    print("Confusion Matrix:")
    print(f"                  Predicted REAL  Predicted SCREEN")
    print(f"  Actual REAL     {cm[0][0]:>14}  {cm[0][1]:>16}")
    print(f"  Actual SCREEN   {cm[1][0]:>14}  {cm[1][1]:>16}")
    
    # Now train final model on ALL data
    print(f"\n{'='*60}")
    print("Training final model on ALL data...")
    
    scaler_final = StandardScaler()
    X_scaled = scaler_final.fit_transform(X)
    
    final_model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        min_samples_leaf=5,
        min_samples_split=10,
        random_state=42,
    )
    final_model.fit(X_scaled, y)
    
    # Feature importance
    print("\nTop 10 Most Important Features:")
    importances = final_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    for rank, idx in enumerate(indices[:10]):
        print(f"  {rank + 1}. {FEATURE_NAMES[idx]:30s} = {importances[idx]:.4f}")
    
    results = {
        'cv_accuracy_mean': float(mean_acc),
        'cv_accuracy_std': float(std_acc),
        'cv_auc_mean': float(mean_auc),
        'fold_accuracies': [float(a) for a in fold_accuracies],
        'confusion_matrix': cm.tolist(),
        'n_real': int(np.sum(y == 0)),
        'n_screen': int(np.sum(y == 1)),
        'n_features': int(X.shape[1]),
        'feature_importances': {FEATURE_NAMES[i]: float(importances[i])
                                for i in indices},
    }
    
    return final_model, scaler_final, results


def main():
    """Main training pipeline."""
    print("="*60)
    print("  RECAPTURE DETECTOR — Training Pipeline")
    print("="*60)
    
    # Determine data directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'image_data')
    
    if not os.path.exists(data_dir):
        print(f"ERROR: Data directory not found: {data_dir}")
        sys.exit(1)
    
    # Step 1: Load dataset
    print("\n[1/3] Loading dataset and extracting features...")
    start = time.time()
    X, y, paths = load_dataset(data_dir)
    feat_time = time.time() - start
    print(f"\n  Feature extraction took {feat_time:.1f}s "
          f"({feat_time / len(y) * 1000:.1f} ms/image avg)")
    print(f"  Feature matrix shape: {X.shape}")
    
    # Step 2: Train and evaluate
    print("\n[2/3] Training and evaluating...")
    model, scaler, results = train_and_evaluate(X, y, n_splits=5)
    
    # Step 3: Save model
    print("\n[3/3] Saving model...")
    artifacts_dir = os.path.join(script_dir, 'artifacts')
    os.makedirs(artifacts_dir, exist_ok=True)
    
    model_path = os.path.join(artifacts_dir, 'model.pkl')
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_names': FEATURE_NAMES,
        'version': '1.0',
    }
    joblib.dump(model_data, model_path, compress=3)
    model_size = os.path.getsize(model_path) / 1024
    print(f"  Model saved to {model_path} ({model_size:.1f} KB)")
    
    # Save results JSON
    results_path = os.path.join(artifacts_dir, 'training_results.json')
    results['feature_extraction_time_ms_per_image'] = feat_time / len(y) * 1000
    results['model_size_kb'] = model_size
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {results_path}")
    
    # Summary
    acc = results['cv_accuracy_mean'] * 100
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"  Cross-validation accuracy: {acc:.1f}%")
    passed = "PASSED" if acc >= 95 else "BELOW TARGET"
    print(f"  {passed} (target: 95%)")
    print(f"  Model size: {model_size:.1f} KB")
    print(f"  Feature extraction: {results['feature_extraction_time_ms_per_image']:.1f} ms/image")
    print(f"{'='*60}")
    
    return results


if __name__ == '__main__':
    main()
