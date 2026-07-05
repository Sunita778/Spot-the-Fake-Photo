"""
features.py — Feature extraction for recapture detection.

Extracts ~25 discriminative features from an image to detect whether it's
a real photo or a photo of a screen (recapture). All features are based on
classical computer vision and signal processing techniques.

Features exploit the physical differences between real photos and screen
recaptures: moiré patterns (frequency domain), screen glare (specular
highlights), reduced dynamic range, altered color statistics, screen pixel
texture (LBP), and visible screen bezels (border analysis).
"""

import cv2
import numpy as np
from scipy import fft as scipy_fft


def _resize_for_processing(img, max_dim=512):
    """Resize image so largest dimension is max_dim, preserving aspect ratio.
    
    This ensures consistent feature extraction regardless of input resolution
    and keeps processing fast (~20ms target).
    """
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img


def _fft_features(gray):
    """Frequency-domain features using 2D FFT.
    
    Screen recaptures exhibit distinctive high-frequency peaks due to moiré
    patterns caused by the interference between the screen's pixel grid and
    the camera sensor.
    
    Returns 5 features:
      - high_freq_ratio: ratio of high-freq energy to total energy
      - mid_freq_ratio: ratio of mid-freq energy to total energy
      - peak_to_mean_hf: peak-to-mean ratio in the high-frequency band
      - spectral_entropy: entropy of the radial power spectrum
      - spectral_kurtosis: kurtosis of the radial power spectrum
    """
    # Compute 2D FFT and shift zero-frequency to center
    f_transform = np.fft.fft2(gray.astype(np.float32))
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift) + 1e-10  # avoid log(0)
    
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    max_radius = min(cy, cx)
    
    # Create radial distance map
    y_coords, x_coords = np.ogrid[:h, :w]
    dist = np.sqrt((y_coords - cy) ** 2 + (x_coords - cx) ** 2)
    
    # Define frequency bands
    low_mask = dist < (max_radius * 0.1)
    mid_mask = (dist >= max_radius * 0.1) & (dist < max_radius * 0.5)
    high_mask = dist >= max_radius * 0.5
    
    total_energy = np.sum(magnitude ** 2)
    low_energy = np.sum(magnitude[low_mask] ** 2)
    mid_energy = np.sum(magnitude[mid_mask] ** 2)
    high_energy = np.sum(magnitude[high_mask] ** 2)
    
    high_freq_ratio = high_energy / (total_energy + 1e-10)
    mid_freq_ratio = mid_energy / (total_energy + 1e-10)
    
    # Peak-to-mean in high-frequency band
    hf_values = magnitude[high_mask]
    peak_to_mean_hf = np.max(hf_values) / (np.mean(hf_values) + 1e-10)
    
    # Radial power spectrum for entropy and kurtosis
    num_bins = 32
    radial_profile = np.zeros(num_bins)
    bin_edges = np.linspace(0, max_radius, num_bins + 1)
    for i in range(num_bins):
        ring = (dist >= bin_edges[i]) & (dist < bin_edges[i + 1])
        if np.any(ring):
            radial_profile[i] = np.mean(magnitude[ring] ** 2)
    
    # Normalize radial profile to probability distribution
    radial_prob = radial_profile / (np.sum(radial_profile) + 1e-10)
    spectral_entropy = -np.sum(radial_prob * np.log2(radial_prob + 1e-10))
    
    # Kurtosis of radial profile
    mean_rp = np.mean(radial_profile)
    std_rp = np.std(radial_profile) + 1e-10
    spectral_kurtosis = np.mean(((radial_profile - mean_rp) / std_rp) ** 4) - 3.0
    
    return [high_freq_ratio, mid_freq_ratio, peak_to_mean_hf,
            spectral_entropy, spectral_kurtosis]


def _laplacian_features(gray):
    """Laplacian-based sharpness and texture features.
    
    Screen recaptures tend to have different sharpness characteristics —
    the double capture process (screen rendering + camera capture) alters
    the edge profile of the image.
    
    Returns 4 features:
      - lap_var: variance of Laplacian (overall sharpness)
      - lap_std_of_local: std of local Laplacian variances (texture consistency)
      - lap_skewness: skewness of Laplacian response
      - center_edge_ratio: ratio of center sharpness to edge sharpness
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    
    lap_var = np.var(lap)
    lap_skewness = float(np.mean(((lap - np.mean(lap)) / (np.std(lap) + 1e-10)) ** 3))
    
    # Local Laplacian variance (divide into 4x4 grid)
    h, w = gray.shape
    block_h, block_w = h // 4, w // 4
    local_vars = []
    for i in range(4):
        for j in range(4):
            block = lap[i * block_h:(i + 1) * block_h,
                        j * block_w:(j + 1) * block_w]
            local_vars.append(np.var(block))
    lap_std_of_local = np.std(local_vars)
    
    # Center vs edge sharpness ratio
    ch, cw = h // 4, w // 4
    center = lap[ch:3 * ch, cw:3 * cw]
    center_var = np.var(center)
    
    # Edge regions (top/bottom/left/right strips)
    edge_regions = [
        lap[:ch, :],           # top
        lap[3 * ch:, :],       # bottom
        lap[:, :cw],           # left
        lap[:, 3 * cw:]        # right
    ]
    edge_var = np.mean([np.var(r) for r in edge_regions])
    center_edge_ratio = center_var / (edge_var + 1e-10)
    
    return [lap_var, lap_std_of_local, lap_skewness, center_edge_ratio]


def _color_features(img_bgr):
    """Color and histogram features.
    
    Screen recaptures have compressed dynamic range (screens can't reproduce
    full brightness), shifted color balance (LCD subpixel rendering), and
    altered saturation characteristics.
    
    Returns 6 features:
      - dynamic_range: effective dynamic range (P99 - P1 of luminance)
      - sat_mean: mean saturation (HSV)
      - sat_std: std of saturation
      - channel_corr_dev: deviation from natural channel correlations
      - hist_entropy: entropy of luminance histogram
      - color_temp_indicator: ratio indicating color temperature shift
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Dynamic range
    p1, p99 = np.percentile(gray, [1, 99])
    dynamic_range = (p99 - p1) / 255.0
    
    # Saturation statistics
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    sat_mean = np.mean(sat)
    sat_std = np.std(sat)
    
    # Channel correlation deviation
    # Real photos have natural correlations between R, G, B channels
    # Screen recaptures distort these correlations
    b, g, r = img_bgr[:, :, 0].astype(np.float32).ravel(), \
              img_bgr[:, :, 1].astype(np.float32).ravel(), \
              img_bgr[:, :, 2].astype(np.float32).ravel()
    
    # Compute pairwise correlations
    rg_corr = np.corrcoef(r, g)[0, 1]
    rb_corr = np.corrcoef(r, b)[0, 1]
    gb_corr = np.corrcoef(g, b)[0, 1]
    # Natural photos typically have high inter-channel correlation
    channel_corr_dev = np.std([rg_corr, rb_corr, gb_corr])
    
    # Luminance histogram entropy
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
    hist_prob = hist / (np.sum(hist) + 1e-10)
    hist_entropy = -np.sum(hist_prob * np.log2(hist_prob + 1e-10))
    
    # Color temperature indicator (blue-ish screens vs warm real lighting)
    mean_b = np.mean(b)
    mean_r = np.mean(r)
    color_temp_indicator = (mean_b - mean_r) / (mean_b + mean_r + 1e-10)
    
    return [dynamic_range, sat_mean, sat_std, channel_corr_dev,
            hist_entropy, color_temp_indicator]


def _lbp_features(gray):
    """Local Binary Pattern texture features.
    
    Screen pixel grids create distinctive micro-texture patterns that differ
    from natural textures. LBP captures these local texture differences
    efficiently.
    
    Returns 4 features:
      - lbp_uniformity: ratio of uniform LBP patterns
      - lbp_entropy: entropy of LBP histogram
      - lbp_mean: mean LBP value
      - lbp_std: std of LBP values
    """
    # Simplified LBP computation (8-neighbor, radius=1)
    h, w = gray.shape
    padded = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    
    # 8 neighbor offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
               (1, 1), (1, 0), (1, -1), (0, -1)]
    
    lbp = np.zeros((h, w), dtype=np.uint8)
    center = padded[1:h + 1, 1:w + 1].astype(np.int16)
    
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = padded[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx].astype(np.int16)
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    
    # LBP histogram
    hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
    hist_prob = hist.astype(np.float64) / (np.sum(hist) + 1e-10)
    
    # Uniform patterns: patterns with at most 2 bit transitions
    def count_transitions(val):
        bits = format(val, '08b')
        transitions = sum(1 for i in range(7) if bits[i] != bits[i + 1])
        transitions += (1 if bits[7] != bits[0] else 0)
        return transitions
    
    uniform_count = sum(hist[v] for v in range(256) if count_transitions(v) <= 2)
    lbp_uniformity = uniform_count / (np.sum(hist) + 1e-10)
    
    lbp_entropy = -np.sum(hist_prob * np.log2(hist_prob + 1e-10))
    lbp_mean = np.mean(lbp.astype(np.float32))
    lbp_std = np.std(lbp.astype(np.float32))
    
    return [lbp_uniformity, lbp_entropy, lbp_mean, lbp_std]


def _glare_features(gray, img_bgr):
    """Glare and specular highlight detection.
    
    Screen recaptures frequently show specular reflections (glare) from the
    screen surface, appearing as bright overexposed patches. These are rare
    in real photos of real objects.
    
    Returns 4 features:
      - bright_pixel_ratio: fraction of near-white pixels
      - largest_bright_blob: size of largest bright connected component
      - bright_center_ratio: ratio of bright pixels in center vs edges
      - glare_saturation_drop: mean saturation drop in bright regions
    """
    h, w = gray.shape
    
    # Bright pixel detection (threshold at 240/255)
    bright_mask = gray > 240
    bright_pixel_ratio = np.sum(bright_mask) / (h * w)
    
    # Largest bright connected component
    if np.sum(bright_mask) > 0:
        bright_u8 = bright_mask.astype(np.uint8) * 255
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bright_u8, connectivity=8)
        if num_labels > 1:
            # Skip background (label 0)
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_bright_blob = np.max(areas) / (h * w)
        else:
            largest_bright_blob = 0.0
    else:
        largest_bright_blob = 0.0
    
    # Spatial distribution of bright pixels (center vs edges)
    ch, cw = h // 4, w // 4
    center_bright = np.sum(bright_mask[ch:3 * ch, cw:3 * cw])
    center_area = (2 * ch) * (2 * cw)
    total_bright = np.sum(bright_mask)
    
    if total_bright > 10:
        bright_center_ratio = (center_bright / center_area) / \
                              (total_bright / (h * w) + 1e-10)
    else:
        bright_center_ratio = 1.0
    
    # Saturation drop in bright regions (glare has low saturation)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    if np.sum(bright_mask) > 10:
        bright_sat = np.mean(sat[bright_mask])
        non_bright_sat = np.mean(sat[~bright_mask])
        glare_saturation_drop = non_bright_sat - bright_sat
    else:
        glare_saturation_drop = 0.0
    
    return [bright_pixel_ratio, largest_bright_blob, bright_center_ratio,
            glare_saturation_drop]


def _border_features(gray):
    """Edge and border analysis.
    
    Screen recaptures often include visible screen bezels or dark borders
    at the edges of the frame. The border regions also tend to have different
    luminance characteristics compared to real photos.
    
    Returns 3 features:
      - border_darkness: mean darkness of border strips relative to center
      - border_gradient: mean gradient magnitude at borders
      - border_uniformity: how uniform the border regions are
    """
    h, w = gray.shape
    border_width = max(h, w) // 20  # 5% border strip
    
    if border_width < 2:
        return [0.0, 0.0, 0.0]
    
    # Extract border strips
    top = gray[:border_width, :]
    bottom = gray[h - border_width:, :]
    left = gray[:, :border_width]
    right = gray[:, w - border_width:]
    
    center = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
    
    border_mean = np.mean([np.mean(top), np.mean(bottom),
                           np.mean(left), np.mean(right)])
    center_mean = np.mean(center)
    
    border_darkness = (center_mean - border_mean) / (center_mean + 1e-10)
    
    # Gradient at borders
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    
    border_grad = np.mean([
        np.mean(grad_mag[:border_width, :]),
        np.mean(grad_mag[h - border_width:, :]),
        np.mean(grad_mag[:, :border_width]),
        np.mean(grad_mag[:, w - border_width:])
    ])
    center_grad = np.mean(grad_mag[h // 4:3 * h // 4, w // 4:3 * w // 4])
    border_gradient = border_grad / (center_grad + 1e-10)
    
    # Border uniformity (low std = uniform = possibly bezel)
    border_stds = [np.std(top), np.std(bottom), np.std(left), np.std(right)]
    border_uniformity = 1.0 / (np.mean(border_stds) + 1e-10)
    # Clip to avoid extreme values
    border_uniformity = min(border_uniformity, 10.0)
    
    return [border_darkness, border_gradient, border_uniformity]


# Feature names for interpretability and debugging
FEATURE_NAMES = [
    # FFT (5)
    'fft_high_freq_ratio', 'fft_mid_freq_ratio', 'fft_peak_to_mean_hf',
    'fft_spectral_entropy', 'fft_spectral_kurtosis',
    # Laplacian (4)
    'lap_variance', 'lap_std_of_local', 'lap_skewness', 'lap_center_edge_ratio',
    # Color (6)
    'color_dynamic_range', 'color_sat_mean', 'color_sat_std',
    'color_channel_corr_dev', 'color_hist_entropy', 'color_temp_indicator',
    # LBP (4)
    'lbp_uniformity', 'lbp_entropy', 'lbp_mean', 'lbp_std',
    # Glare (4)
    'glare_bright_pixel_ratio', 'glare_largest_bright_blob',
    'glare_bright_center_ratio', 'glare_saturation_drop',
    # Border (3)
    'border_darkness', 'border_gradient', 'border_uniformity',
]


def extract_features(image_path_or_array):
    """Extract all features from an image.
    
    Args:
        image_path_or_array: Either a file path (str) or a BGR numpy array.
    
    Returns:
        np.ndarray: Feature vector of shape (26,)
    
    Raises:
        ValueError: If image cannot be loaded or is invalid.
    """
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
        if img is None:
            raise ValueError(f"Could not load image: {image_path_or_array}")
    else:
        img = image_path_or_array
    
    # Resize for consistent and fast processing
    img = _resize_for_processing(img, max_dim=512)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    features = []
    features.extend(_fft_features(gray))
    features.extend(_laplacian_features(gray))
    features.extend(_color_features(img))
    features.extend(_lbp_features(gray))
    features.extend(_glare_features(gray, img))
    features.extend(_border_features(gray))
    
    return np.array(features, dtype=np.float64)
