from typing import Dict, Tuple, Union
from pathlib import Path
import cv2
import numpy as np

from config import INPUT_IMAGE_SIZE


def load_image_rgb(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = INPUT_IMAGE_SIZE,
) -> np.ndarray:
    """Load an image from disk as RGB uint8 and resize to target_size (W, H)."""
    path_str = str(image_path)
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to read image at: {path_str}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if target_size is not None and (rgb.shape[1], rgb.shape[0]) != target_size:
        rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
    return rgb


def to_grayscale(rgb_img: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image to single-channel grayscale uint8."""
    if rgb_img.ndim == 2:
        return rgb_img.astype(np.uint8)
    return cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)


def apply_clahe(
    gray_img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local concrete surface contrast using CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray_img)


def apply_gaussian_blur(
    gray_img: np.ndarray,
    ksize: Tuple[int, int] = (5, 5),
    sigma: float = 1.0,
) -> np.ndarray:
    """Suppress fine concrete aggregate noise before edge/threshold operations."""
    return cv2.GaussianBlur(gray_img, ksize, sigmaX=sigma)


def compute_sobel_magnitude(blur_img: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude (uint8, 0..255)."""
    grad_x = cv2.Sobel(blur_img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur_img, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    max_val = float(magnitude.max())
    if max_val > 1e-6:
        norm_mag = np.clip((magnitude / max_val) * 255.0, 0, 255).astype(np.uint8)
    else:
        norm_mag = np.zeros_like(blur_img, dtype=np.uint8)
    return norm_mag


def compute_canny_edges(
    blur_img: np.ndarray,
    low_threshold: int = 50,
    high_threshold: int = 150,
) -> np.ndarray:
    """Detect sharp crack boundaries using Canny edge detector."""
    return cv2.Canny(blur_img, threshold1=low_threshold, threshold2=high_threshold)


def compute_otsu_binary(blur_img: np.ndarray) -> Tuple[float, np.ndarray]:
    """Segment dark crack candidates from concrete background via inverted Otsu."""
    thresh_val, binary = cv2.threshold(
        blur_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return float(thresh_val), binary


def apply_morphology(
    gray_or_clahe: np.ndarray,
    binary_img: np.ndarray,
    kernel_size: int = 3,
) -> Dict[str, np.ndarray]:
    """Apply morphological black-hat (for dark crack valleys) and binary clean-up."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    large_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    blackhat = cv2.morphologyEx(gray_or_clahe, cv2.MORPH_BLACKHAT, large_kernel)
    opened = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    return {
        "blackhat": blackhat,
        "opened": opened,
        "closed": closed,
    }


def run_dip_pipeline(rgb_img: np.ndarray) -> Dict[str, object]:
    """Execute the full DIP preprocessing pipeline on a single RGB image."""
    gray = to_grayscale(rgb_img)
    clahe = apply_clahe(gray)
    blurred = apply_gaussian_blur(clahe)
    sobel = compute_sobel_magnitude(blurred)
    canny = compute_canny_edges(blurred)
    otsu_thresh, otsu_binary = compute_otsu_binary(blurred)
    morph = apply_morphology(clahe, otsu_binary)

    return {
        "rgb": rgb_img,
        "gray": gray,
        "clahe": clahe,
        "blurred": blurred,
        "sobel": sobel,
        "canny": canny,
        "otsu_thresh": otsu_thresh,
        "otsu_binary": otsu_binary,
        "blackhat": morph["blackhat"],
        "morph_opened": morph["opened"],
        "morph_closed": morph["closed"],
    }
