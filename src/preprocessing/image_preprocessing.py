"""Fundus image preprocessing routines for RetinaAI.

Implements safe image loading, EXIF orientation correction, RGB conversion,
conservative dark-border cropping, and standardized resizing to 224x224.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
from PIL import Image, ImageOps

from src.utils.constants import (
    DARK_BORDER_PADDING_RATIO,
    DARK_BORDER_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
)
from src.utils.logger import get_logger

logger = get_logger("ImagePreprocessing")


class ImageProcessingError(Exception):
    """Custom exception raised when image loading or processing fails."""
    pass


def load_retinal_image(image_path: Union[str, Path]) -> Image.Image:
    """Loads a retinal fundus image safely, applies EXIF transposition, and converts to RGB.
    
    Args:
        image_path: Path to the image file.
        
    Returns:
        Loaded PIL Image in RGB format.
        
    Raises:
        ImageProcessingError: If the image cannot be read or decoded.
    """
    path = Path(image_path)
    if not path.is_file():
        raise ImageProcessingError(f"Image file does not exist: {path}")

    try:
        with Image.open(path) as img:
            # Correct EXIF rotation/transposition if metadata exists
            transposed = ImageOps.exif_transpose(img)
            # Ensure full loading into memory and conversion to standard RGB
            rgb_image = transposed.convert("RGB")
            return rgb_image
    except Exception as e:
        logger.error(f"Failed to load image from {path}: {e}")
        raise ImageProcessingError(f"Corrupt or unreadable image '{path.name}': {e}") from e


def crop_dark_borders(
    image: Image.Image,
    threshold: int = DARK_BORDER_THRESHOLD,
    padding_ratio: float = DARK_BORDER_PADDING_RATIO,
) -> Image.Image:
    """Applies a conservative dark-border crop to remove unilluminated background.
    
    Preserves all anatomical retinal structures without aggressive clipping.
    
    Args:
        image: Input PIL Image in RGB mode.
        threshold: Pixel intensity threshold below which pixels are treated as background.
        padding_ratio: Fractional padding added to bounding box to prevent edge clipping.
        
    Returns:
        Cropped PIL Image, or the original image if the crop area is degenerate.
    """
    # Convert image to numpy array to compute intensity mask
    arr = np.asarray(image)
    if arr.ndim == 3:
        # Grayscale approximation via channel maximum or luminance
        gray = np.max(arr, axis=2)
    else:
        gray = arr

    mask = gray > threshold
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    # If image is entirely dark or degenerate, safely return original
    if not np.any(rows) or not np.any(cols):
        logger.warning("Image is completely dark; returning original without crop.")
        return image

    h, w = gray.shape
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]

    crop_w = xmax - xmin + 1
    crop_h = ymax - ymin + 1

    # Safety guard: ensure crop covers a plausible retinal field (> 15% width & height)
    if crop_w < int(w * 0.15) or crop_h < int(h * 0.15):
        logger.warning(f"Detected bounding box ({crop_w}x{crop_h}) is too small; returning original.")
        return image

    # Add conservative padding to ensure no perimeter vessels are clipped
    pad_x = int(crop_w * padding_ratio)
    pad_y = int(crop_h * padding_ratio)

    ymin_pad = max(0, ymin - pad_y)
    ymax_pad = min(h, ymax + pad_y + 1)
    xmin_pad = max(0, xmin - pad_x)
    xmax_pad = min(w, xmax + pad_x + 1)

    # PIL crop takes box = (left, upper, right, lower)
    cropped = image.crop((xmin_pad, ymin_pad, xmax_pad, ymax_pad))
    return cropped


def resize_image(
    image: Image.Image,
    target_size: Tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> Image.Image:
    """Resizes a retinal image to the target dimensions using high-quality interpolation.
    
    Args:
        image: PIL Image to resize.
        target_size: Tuple of (width, height), default (224, 224).
        resample: Interpolation filter (LANCZOS provides sharp anti-aliasing).
        
    Returns:
        Resized PIL Image.
    """
    if image.size == target_size:
        return image
    return image.resize(target_size, resample=resample)


def preprocess_image(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
    threshold: int = DARK_BORDER_THRESHOLD,
    padding_ratio: float = DARK_BORDER_PADDING_RATIO,
) -> Image.Image:
    """Executes the standard deterministic preprocessing pipeline for a single retinal image.
    
    Steps:
    1. Safe load & EXIF correction
    2. Convert to RGB
    3. Conservative dark-border crop
    4. High-quality resize to target dimensions
    
    Args:
        image_path: Path to raw input image.
        target_size: Output resolution (width, height), default (224, 224).
        threshold: Intensity threshold for dark-border detection.
        padding_ratio: Fractional padding around the detected retinal disc.
        
    Returns:
        Preprocessed PIL Image of dimensions target_size in RGB mode.
    """
    raw_img = load_retinal_image(image_path)
    cropped_img = crop_dark_borders(raw_img, threshold=threshold, padding_ratio=padding_ratio)
    resized_img = resize_image(cropped_img, target_size=target_size)
    return resized_img


def preprocess_image_with_intermediates(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
) -> Dict[str, Image.Image]:
    """Runs preprocessing and returns intermediate stages for visualization and auditing.
    
    Returns:
        Dictionary with keys: 'original', 'cropped', 'resized'.
    """
    raw_img = load_retinal_image(image_path)
    cropped_img = crop_dark_borders(raw_img)
    resized_img = resize_image(cropped_img, target_size=target_size)
    return {
        "original": raw_img,
        "cropped": cropped_img,
        "resized": resized_img,
    }
