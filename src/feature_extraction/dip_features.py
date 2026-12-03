from typing import List
import cv2
import numpy as np
from scipy.stats import skew, kurtosis
from skimage.feature import hog, local_binary_pattern

try:
    from skimage.feature import graycomatrix, graycoprops
except ImportError:  # Fallback for older scikit-image releases
    from skimage.feature import greycomatrix as graycomatrix
    from skimage.feature import greycoprops as graycoprops

from src.preprocessing.image_preprocessing import run_dip_pipeline


def _safe_stat(arr: np.ndarray) -> List[float]:
    flat = arr.astype(np.float64).ravel()
    mean_v = float(np.mean(flat))
    std_v = float(np.std(flat))
    min_v = float(np.min(flat))
    max_v = float(np.max(flat))
    p10, p25, p50, p75, p90 = [float(x) for x in np.percentile(flat, [10, 25, 50, 75, 90])]
    if std_v < 1e-8:
        skew_v, kurt_v = 0.0, 0.0
    else:
        skew_v = float(skew(flat))
        kurt_v = float(kurtosis(flat))
    return [mean_v, std_v, min_v, max_v, p10, p25, p50, p75, p90, skew_v, kurt_v]


def extract_dip_features(rgb_img: np.ndarray) -> np.ndarray:
    """
    Extract handcrafted DIP features for concrete crack detection:
      1. Grayscale intensity statistics (11)
      2. Normalized 16-bin grayscale histogram (16)
      3. GLCM texture properties: contrast, homogeneity, energy, correlation (8)
      4. Uniform LBP histogram (10)
      5. Compact HOG descriptors on 64x64 patch (8)
      6. Sobel gradient magnitude statistics (5)
      7. Canny edge density & contour count (3)
      8. Otsu threshold & foreground ratio (2)
      9. Morphological black-hat & connected-component geometry (6)
    Total: 69 float32 features.
    """
    stages = run_dip_pipeline(rgb_img)
    gray = stages["gray"]
    clahe = stages["clahe"]
    sobel = stages["sobel"]
    canny = stages["canny"]
    otsu_thresh = float(stages["otsu_thresh"])
    otsu_binary = stages["otsu_binary"]
    blackhat = stages["blackhat"]
    morph_closed = stages["morph_closed"]

    features: List[float] = []

    # 1. Grayscale intensity statistics (11)
    features.extend(_safe_stat(gray))

    # 2. Normalized 16-bin grayscale histogram (16)
    hist, _ = np.histogram(gray, bins=16, range=(0, 256))
    hist_norm = hist.astype(np.float64) / max(float(gray.size), 1.0)
    features.extend(hist_norm.tolist())

    # 3. GLCM texture features across distances [1, 2] & 4 angles (8)
    quantized = (clahe // 8).astype(np.uint8)  # 32 gray levels for fast CPU GLCM
    glcm = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=32,
        symmetric=True,
        normed=True,
    )
    for prop_name in ("contrast", "homogeneity", "energy", "correlation"):
        vals = graycoprops(glcm, prop_name)
        features.append(float(np.mean(vals)))
        features.append(float(np.std(vals)))

    # 4. Uniform LBP histogram (10 bins for P=8, R=1)
    lbp = local_binary_pattern(clahe, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    lbp_hist = lbp_hist.astype(np.float64) / max(float(lbp.size), 1.0)
    features.extend(lbp_hist.tolist())

    # 5. HOG summary statistics on 64x64 resized grayscale (8)
    small_gray = cv2.resize(clahe, (64, 64), interpolation=cv2.INTER_AREA)
    hog_vec = hog(
        small_gray,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    hog_reshaped = hog_vec.reshape(-1, 8)
    features.extend(np.mean(hog_reshaped, axis=0).tolist())

    # 6. Sobel gradient magnitude statistics (5)
    sobel_f = sobel.astype(np.float64)
    features.extend([
        float(np.mean(sobel_f)),
        float(np.std(sobel_f)),
        float(np.max(sobel_f)),
        float(np.percentile(sobel_f, 90)),
        float(np.mean(sobel_f > 60.0)),
    ])

    # 7. Canny edge density & component summary (3)
    edge_density = float(np.mean(canny > 0))
    num_edge_labels, _, edge_stats, _ = cv2.connectedComponentsWithStats(canny)
    edge_areas = edge_stats[1:, cv2.CC_STAT_AREA] if num_edge_labels > 1 else np.array([0])
    features.extend([
        edge_density,
        float(max(num_edge_labels - 1, 0)),
        float(np.max(edge_areas)) / max(float(canny.size), 1.0),
    ])

    # 8. Otsu threshold & foreground ratio (2)
    otsu_ratio = float(np.mean(otsu_binary > 0))
    features.extend([otsu_thresh / 255.0, otsu_ratio])

    # 9. Morphological black-hat & closed mask geometry (6)
    bh_f = blackhat.astype(np.float64)
    morph_ratio = float(np.mean(morph_closed > 0))
    num_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(morph_closed)
    if num_cc > 1:
        areas = cc_stats[1:, cv2.CC_STAT_AREA]
        widths = np.maximum(cc_stats[1:, cv2.CC_STAT_WIDTH], 1)
        heights = np.maximum(cc_stats[1:, cv2.CC_STAT_HEIGHT], 1)
        max_area_ratio = float(np.max(areas)) / max(float(morph_closed.size), 1.0)
        aspect_ratios = np.maximum(widths / heights, heights / widths)
        max_elongation = float(np.max(aspect_ratios))
    else:
        max_area_ratio = 0.0
        max_elongation = 0.0

    features.extend([
        float(np.mean(bh_f)),
        float(np.std(bh_f)),
        float(np.percentile(bh_f, 95)),
        morph_ratio,
        max_area_ratio,
        max_elongation,
    ])

    vec = np.nan_to_num(np.array(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def get_dip_feature_names() -> List[str]:
    names: List[str] = []
    for stat in ("mean", "std", "min", "max", "p10", "p25", "p50", "p75", "p90", "skew", "kurtosis"):
        names.append(f"gray_{stat}")
    for i in range(16):
        names.append(f"gray_hist_bin_{i}")
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        names.append(f"glcm_{prop}_mean")
        names.append(f"glcm_{prop}_std")
    for i in range(10):
        names.append(f"lbp_bin_{i}")
    for i in range(8):
        names.append(f"hog_orient_{i}")
    for stat in ("mean", "std", "max", "p90", "high_ratio"):
        names.append(f"sobel_{stat}")
    names.extend(["canny_edge_density", "canny_component_count", "canny_max_component_ratio"])
    names.extend(["otsu_threshold_norm", "otsu_foreground_ratio"])
    names.extend([
        "blackhat_mean",
        "blackhat_std",
        "blackhat_p95",
        "morph_closed_ratio",
        "morph_max_area_ratio",
        "morph_max_elongation",
    ])
    return names
