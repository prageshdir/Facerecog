import base64
import logging
from typing import Tuple, Dict, Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode a base64-encoded image string to a NumPy array (BGR)."""
    try:
        # Strip data URI prefix if present
        if "," in b64_string:
            b64_string = b64_string.split(",", 1)[1]
        image_bytes = base64.b64decode(b64_string)
        np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode image from base64 string")
        return frame
    except Exception as e:
        logger.error(f"Error decoding base64 image: {e}")
        raise


def encode_image_base64(image: np.ndarray) -> str:
    """Encode a NumPy image array (BGR) to a base64 string."""
    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ValueError("Failed to encode image to JPEG")
    b64_bytes = base64.b64encode(buffer.tobytes())
    return b64_bytes.decode("utf-8")


def resize_frame(frame: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize a frame to the target size using INTER_AREA for shrinking, INTER_LINEAR for enlarging."""
    h, w = frame.shape[:2]
    target_w, target_h = target_size
    if h > target_h or w > target_w:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_LINEAR
    return cv2.resize(frame, target_size, interpolation=interpolation)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize image pixel values to [0, 1] as float32."""
    return image.astype(np.float32) / 255.0


def extract_silhouette(frame: np.ndarray, bg_subtractor) -> np.ndarray:
    """
    Extract a human silhouette from a frame using background subtraction.
    Returns a binary mask of the foreground silhouette.
    """
    fg_mask = bg_subtractor.apply(frame)
    # Threshold to binary
    _, binary_mask = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)
    # Morphological operations to clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_DILATE, kernel, iterations=1)
    return binary_mask


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to improve contrast in low-light images.
    """
    if len(image.shape) == 3:
        # Convert BGR to LAB, apply CLAHE to L channel
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_channel)
        lab_merged = cv2.merge([l_clahe, a_channel, b_channel])
        enhanced = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)
    else:
        # Grayscale image
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
    return enhanced


def validate_frame_quality(frame: np.ndarray) -> Dict[str, Any]:
    """
    Validate the quality of an input frame.

    Returns a dict with:
      - blur_score: Laplacian variance (higher = sharper)
      - brightness: mean pixel intensity in [0, 255]
      - contrast: standard deviation of pixel intensity
      - is_usable: bool indicating if frame passes quality thresholds
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

    # Blur detection via Laplacian variance
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Brightness (mean intensity)
    brightness = float(np.mean(gray))

    # Contrast (std deviation)
    contrast = float(np.std(gray))

    # Thresholds
    min_blur_score = 50.0      # Below this → too blurry
    min_brightness = 30.0     # Below this → too dark
    max_brightness = 230.0    # Above this → overexposed
    min_contrast = 20.0       # Below this → low contrast

    is_usable = (
        blur_score >= min_blur_score
        and min_brightness <= brightness <= max_brightness
        and contrast >= min_contrast
    )

    return {
        "blur_score": blur_score,
        "brightness": brightness,
        "contrast": contrast,
        "is_usable": is_usable,
        "issues": {
            "too_blurry": blur_score < min_blur_score,
            "too_dark": brightness < min_brightness,
            "overexposed": brightness > max_brightness,
            "low_contrast": contrast < min_contrast,
        },
    }
