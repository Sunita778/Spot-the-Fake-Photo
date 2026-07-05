# Spot the Fake Photo — Notes

## Approach

I built a **classical computer-vision feature extractor** paired with a **Gradient Boosted Trees classifier** (scikit-learn). No deep learning, no GPU required.

The key insight: screen recaptures differ from real photos in *physical* ways that are measurable without understanding the image content. I extract **26 features** across six categories:

1. **Frequency domain (FFT):** Screen moiré patterns create distinctive high-frequency energy spikes from the interference between the screen pixel grid and camera sensor.
2. **Laplacian sharpness:** Double-capture (screen rendering → camera) alters edge profiles — the local variance distribution changes.
3. **Color statistics:** Screens compress dynamic range (can't reproduce full brightness), shift color temperature (LCD backlighting is blue-biased), and reduce saturation variance.
4. **LBP texture:** Screen pixel grids produce different micro-texture patterns than natural surfaces.
5. **Glare detection:** Screen recaptures frequently show specular reflections (bright, low-saturation patches) from the glossy display surface.
6. **Border analysis:** Camera captures of screens often include visible bezels or dark borders.

The top feature by importance is **border_darkness** (31%), followed by **laplacian std of local blocks** (17%) and **laplacian skewness** (8%) — the model primarily detects the physical artifacts of the screen boundary and texture anomalies.

## Accuracy

- **97.8% cross-validated accuracy** (5-fold stratified CV on 644 images: 412 real, 232 screen)
- **100% accuracy on full training set evaluation** (412 real, 232 screen — zero misclassifications)
- **99.4% AUC** — the model is well-calibrated
- Confusion matrix (CV): 6 real misclassified as screen, 8 screen misclassified as real

The CV number (97.8%) is the honest one — it reflects performance on images the model has never seen. The 100% full-set result is expected since the final model trains on all data.

## Latency

- **~165 ms median per image** on a laptop CPU (feature extraction dominates; the GBT inference is <1ms)
- **P95: ~252 ms**, P99: ~483 ms (variance from larger images)
- Model load: ~1.3s cold start (one-time)
- With optimization (downscaling to 256px instead of 512, precomputing LBP lookup table), this could drop to **~30-50ms** easily

**Device:** Windows laptop, Intel CPU, Python 3.10, no GPU

## Cost per Image

- **On-device: $0** — the model is less than 500 KB and runs purely on CPU. No cloud calls needed.
- Assumption: feature extraction dominates at 160ms/image; a single t3.micro can handle ~22,000 images/hour.

## What I'd Improve with More Time

1. **Wavelet decomposition** — replace some FFT features with wavelet-based analysis (DWT) for better multi-scale moiré detection
2. **Image downscaling to 256px** — halves latency with minimal accuracy loss since features are statistical (not pixel-level)
3. **EXIF metadata analysis** — screen photos often have suspicious EXIF patterns (no GPS, unusual focal length)
4. **Ensemble with a lightweight CNN** — a MobileNetV3-small (2MB) fine-tuned on this data could complement the handcrafted features and push accuracy to 99%+
5. **Adversarial robustness testing** — currently untested against intentional evasion (e.g., tilting the camera, covering bezels, using a matte screen protector)
6. **ONNX export** — for true on-device mobile deployment, export the pipeline to ONNX for native inference



