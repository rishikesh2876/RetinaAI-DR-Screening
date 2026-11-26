"""System-wide constants, severity class mappings, and default parameters for RetinaAI."""

from typing import Dict, List

# Diabetic Retinopathy 5-grade clinical severity classification
DR_CLASS_MAPPING: Dict[int, str] = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

DR_CLASS_NAMES: List[str] = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

NUM_CLASSES: int = 5

# ImageNet normalization statistics
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# Default image input resolution
DEFAULT_IMAGE_SIZE: int = 224

# Default deterministic reproducibility seed
DEFAULT_RANDOM_SEED: int = 42

# Default dataset split proportions
SPLIT_PROPORTIONS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

# Image loading and preprocessing parameters
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
DARK_BORDER_THRESHOLD: int = 10
DARK_BORDER_PADDING_RATIO: float = 0.01
