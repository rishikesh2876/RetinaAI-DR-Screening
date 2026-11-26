"""Image Quality Agent for RetinaAI Diabetic Retinopathy Screening Pipeline.

This agent assesses input retinal fundus photographs for:
1. Blur (variance of Laplacian on the green retinal channel).
2. Exposure (mean grayscale intensity across retinal pixels).
3. Automated grading viability decision (continue_automated_grading: bool).

Strict scope boundaries:
- Does NOT detect diabetic retinopathy or diagnose pathology.
- Does NOT identify retinal lesions.
- Does NOT assess DR severity.
- Does NOT generate attention maps or XAI overlays.
- Does NOT perform clinical decision-making.
"""

from pathlib import Path
from typing import Union, Optional, Tuple, List, Any
import numpy as np
import cv2
from PIL import Image

from src.schemas.agent_schemas import (
    BlurStatus,
    ExposureStatus,
    OverallQualityStatus,
    QualityReport,
)


class ImageQualityAgent:
    """Specialist agent for assessing retinal fundus image gradability and illumination.
    
    Attributes:
        blur_excessive_thresh: Threshold below which image has excessive blur (< 5.0).
        blur_borderline_thresh: Threshold up to which image is borderline blur (5.0 <= var <= 25.0).
        exposure_severe_under_thresh: Threshold below which image is severely underexposed (< 25.0).
        exposure_borderline_under_thresh: Threshold below which image is borderline underexposed (25.0 <= mean < 35.0).
        exposure_borderline_over_thresh: Threshold above which image is borderline overexposed (215.0 < mean <= 230.0).
        exposure_severe_over_thresh: Threshold above which image is severely overexposed (> 230.0).
        target_max_dim: Longest dimension for proportional resizing (default: 512).
        min_resolution: Minimum allowed dimensions (width, height) (default: 224, 224).
        bg_intensity_threshold: Grayscale threshold to segment retinal tissue from dark background (> 10).
    """

    def __init__(
        self,
        blur_excessive_thresh: float = 5.0,
        blur_borderline_thresh: float = 25.0,
        exposure_severe_under_thresh: float = 25.0,
        exposure_borderline_under_thresh: float = 35.0,
        exposure_borderline_over_thresh: float = 215.0,
        exposure_severe_over_thresh: float = 230.0,
        target_max_dim: int = 512,
        min_resolution: Tuple[int, int] = (224, 224),
        bg_intensity_threshold: int = 10,
    ) -> None:
        self.blur_excessive_thresh = blur_excessive_thresh
        self.blur_borderline_thresh = blur_borderline_thresh
        self.exposure_severe_under_thresh = exposure_severe_under_thresh
        self.exposure_borderline_under_thresh = exposure_borderline_under_thresh
        self.exposure_borderline_over_thresh = exposure_borderline_over_thresh
        self.exposure_severe_over_thresh = exposure_severe_over_thresh
        self.target_max_dim = target_max_dim
        self.min_resolution = min_resolution
        self.bg_intensity_threshold = bg_intensity_threshold

    def assess_image(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        image_id: Optional[str] = None,
    ) -> QualityReport:
        """Assesses retinal fundus image quality and determines if grading should proceed.
        
        Args:
            image_input: File path, Path object, numpy array (RGB/BGR/Grayscale), or PIL Image.
            image_id: Optional unique identifier. Defaults to filename stem or descriptive string.
            
        Returns:
            QualityReport dataclass containing blur, exposure, and grading decision.
        """
        # Step 1: Load and resolve input into RGB numpy array
        rgb_img, resolved_id, err_msg = self._load_image(image_input, image_id)
        if rgb_img is None:
            return QualityReport(
                image_id=resolved_id,
                blur_variance=None,
                blur_status=BlurStatus.INVALID_INPUT.value,
                mean_retinal_intensity=None,
                exposure_status=ExposureStatus.INVALID_INPUT.value,
                overall_status=OverallQualityStatus.INVALID_INPUT.value,
                continue_automated_grading=False,
                quality_warnings=[],
                rejection_reason=f"Invalid image input: {err_msg}",
            )

        # Step 2: Validate resolution against minimum requirements (>= 224x224)
        h, w = rgb_img.shape[:2]
        min_w, min_h = self.min_resolution
        if w < min_w or h < min_h:
            return QualityReport(
                image_id=resolved_id,
                blur_variance=None,
                blur_status=BlurStatus.INVALID_INPUT.value,
                mean_retinal_intensity=None,
                exposure_status=ExposureStatus.INVALID_INPUT.value,
                overall_status=OverallQualityStatus.INVALID_INPUT.value,
                continue_automated_grading=False,
                quality_warnings=[],
                rejection_reason=(
                    f"Image resolution ({w}x{h}) is below the minimum required resolution "
                    f"({min_w}x{min_h}). Automated grading cannot proceed."
                ),
            )

        # Step 3: Proportional resize to target_max_dim (512px) preserving aspect ratio
        resized_rgb = self._proportional_resize(rgb_img, self.target_max_dim)

        # Step 4: Mask retinal region (exclude circular dark background > 10 intensity)
        gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
        retinal_mask = gray > self.bg_intensity_threshold

        if not np.any(retinal_mask):
            # Completely dark image with no retinal pixels
            return QualityReport(
                image_id=resolved_id,
                blur_variance=0.0,
                blur_status=BlurStatus.EXCESSIVE_BLUR.value,
                mean_retinal_intensity=0.0,
                exposure_status=ExposureStatus.SEVERELY_UNDEREXPOSED.value,
                overall_status=OverallQualityStatus.REJECT.value,
                continue_automated_grading=False,
                quality_warnings=[],
                rejection_reason=(
                    "Image is completely dark or lacks recognizable retinal structure "
                    f"(no pixels with intensity > {self.bg_intensity_threshold})."
                ),
            )

        # Step 5: Compute Blur Variance on Green Channel of Retinal Region
        green_channel = resized_rgb[:, :, 1]
        laplacian = cv2.Laplacian(green_channel, cv2.CV_64F)
        blur_variance = float(laplacian[retinal_mask].var())

        # Step 6: Compute Exposure (Mean Grayscale Intensity on Retinal Pixels)
        mean_retinal_intensity = float(gray[retinal_mask].mean())

        # Step 7: Classify Blur
        if blur_variance < self.blur_excessive_thresh:
            blur_status = BlurStatus.EXCESSIVE_BLUR
        elif blur_variance <= self.blur_borderline_thresh:
            blur_status = BlurStatus.BORDERLINE_BLUR
        else:
            blur_status = BlurStatus.SHARP

        # Step 8: Classify Exposure
        if mean_retinal_intensity < self.exposure_severe_under_thresh:
            exposure_status = ExposureStatus.SEVERELY_UNDEREXPOSED
        elif mean_retinal_intensity < self.exposure_borderline_under_thresh:
            exposure_status = ExposureStatus.BORDERLINE_UNDEREXPOSED
        elif mean_retinal_intensity <= self.exposure_borderline_over_thresh:
            exposure_status = ExposureStatus.NORMAL_EXPOSURE
        elif mean_retinal_intensity <= self.exposure_severe_over_thresh:
            exposure_status = ExposureStatus.BORDERLINE_OVEREXPOSED
        else:
            exposure_status = ExposureStatus.SEVERELY_OVEREXPOSED

        # Step 9: Synthesize Overall Quality Decision
        return self._make_decision(
            resolved_id=resolved_id,
            blur_variance=blur_variance,
            blur_status=blur_status,
            mean_retinal_intensity=mean_retinal_intensity,
            exposure_status=exposure_status,
        )

    def _make_decision(
        self,
        resolved_id: str,
        blur_variance: float,
        blur_status: BlurStatus,
        mean_retinal_intensity: float,
        exposure_status: ExposureStatus,
    ) -> QualityReport:
        """Determines whether to continue automated DR grading based on quality metrics."""
        severe_rejections: List[str] = []
        quality_warnings: List[str] = []

        # Check severe conditions
        if blur_status == BlurStatus.EXCESSIVE_BLUR:
            severe_rejections.append(
                f"Excessive blur detected (variance: {blur_variance:.2f} < {self.blur_excessive_thresh:.1f})"
            )
        if exposure_status == ExposureStatus.SEVERELY_UNDEREXPOSED:
            severe_rejections.append(
                f"Severe underexposure detected (mean intensity: {mean_retinal_intensity:.2f} < {self.exposure_severe_under_thresh:.1f})"
            )
        elif exposure_status == ExposureStatus.SEVERELY_OVEREXPOSED:
            severe_rejections.append(
                f"Severe overexposure detected (mean intensity: {mean_retinal_intensity:.2f} > {self.exposure_severe_over_thresh:.1f})"
            )

        if severe_rejections:
            rejection_text = "Automated grading aborted due to unacceptable image quality: " + "; ".join(severe_rejections)
            return QualityReport(
                image_id=resolved_id,
                blur_variance=round(blur_variance, 4),
                blur_status=blur_status.value,
                mean_retinal_intensity=round(mean_retinal_intensity, 4),
                exposure_status=exposure_status.value,
                overall_status=OverallQualityStatus.REJECT.value,
                continue_automated_grading=False,
                quality_warnings=[],
                rejection_reason=rejection_text,
            )

        # Check borderline conditions
        if blur_status == BlurStatus.BORDERLINE_BLUR:
            quality_warnings.append(
                f"Borderline blur detected (variance: {blur_variance:.2f} in [{self.blur_excessive_thresh:.1f}, {self.blur_borderline_thresh:.1f}]). Diagnostic confidence may be reduced."
            )
        if exposure_status == ExposureStatus.BORDERLINE_UNDEREXPOSED:
            quality_warnings.append(
                f"Borderline underexposure detected (mean intensity: {mean_retinal_intensity:.2f} in [{self.exposure_severe_under_thresh:.1f}, {self.exposure_borderline_under_thresh:.1f}]). Diagnostic confidence may be reduced."
            )
        elif exposure_status == ExposureStatus.BORDERLINE_OVEREXPOSED:
            quality_warnings.append(
                f"Borderline overexposure detected (mean intensity: {mean_retinal_intensity:.2f} in [{self.exposure_borderline_over_thresh:.1f}, {self.exposure_severe_over_thresh:.1f}]). Diagnostic confidence may be reduced."
            )

        if quality_warnings:
            return QualityReport(
                image_id=resolved_id,
                blur_variance=round(blur_variance, 4),
                blur_status=blur_status.value,
                mean_retinal_intensity=round(mean_retinal_intensity, 4),
                exposure_status=exposure_status.value,
                overall_status=OverallQualityStatus.BORDERLINE.value,
                continue_automated_grading=True,
                quality_warnings=quality_warnings,
                rejection_reason=None,
            )

        # Clean PASS
        return QualityReport(
            image_id=resolved_id,
            blur_variance=round(blur_variance, 4),
            blur_status=blur_status.value,
            mean_retinal_intensity=round(mean_retinal_intensity, 4),
            exposure_status=exposure_status.value,
            overall_status=OverallQualityStatus.PASS.value,
            continue_automated_grading=True,
            quality_warnings=[],
            rejection_reason=None,
        )

    @staticmethod
    def _proportional_resize(img: np.ndarray, target_max: int) -> np.ndarray:
        """Resizes image such that the longest dimension is target_max, preserving aspect ratio."""
        h, w = img.shape[:2]
        max_dim = max(h, w)
        if max_dim == 0:
            return img
        scale = float(target_max) / float(max_dim)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(img, (new_w, new_h), interpolation=interp)

    @staticmethod
    def _load_image(
        image_input: Union[str, Path, np.ndarray, Image.Image],
        image_id: Optional[str],
    ) -> Tuple[Optional[np.ndarray], str, Optional[str]]:
        """Loads and normalizes input into a uint8 RGB numpy array."""
        # 1. Path or filename
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            resolved_id = image_id or p.stem
            if not p.exists():
                return None, resolved_id, f"File does not exist: {p}"
            try:
                # Use PIL to read robustly across PNG, JPG, TIFF
                with Image.open(p) as pil_img:
                    pil_rgb = pil_img.convert("RGB")
                    return np.array(pil_rgb, dtype=np.uint8), resolved_id, None
            except Exception as e:
                return None, resolved_id, f"Could not decode image file: {e}"

        # 2. PIL Image
        if isinstance(image_input, Image.Image):
            resolved_id = image_id or "pil_image"
            try:
                pil_rgb = image_input.convert("RGB")
                return np.array(pil_rgb, dtype=np.uint8), resolved_id, None
            except Exception as e:
                return None, resolved_id, f"Could not process PIL image: {e}"

        # 3. Numpy array
        if isinstance(image_input, np.ndarray):
            resolved_id = image_id or "numpy_image"
            arr = image_input
            if arr.dtype != np.uint8:
                # If float in [0, 1] or [0, 255]
                if np.issubdtype(arr.dtype, np.floating):
                    if arr.max() <= 1.0 and arr.min() >= 0.0:
                        arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                    else:
                        arr = arr.clip(0, 255).astype(np.uint8)
                else:
                    arr = arr.clip(0, 255).astype(np.uint8)

            if arr.ndim == 2:
                # Grayscale to RGB
                rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                return rgb, resolved_id, None
            elif arr.ndim == 3:
                channels = arr.shape[2]
                if channels == 3:
                    return arr, resolved_id, None
                elif channels == 4:
                    # RGBA to RGB
                    rgb = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
                    return rgb, resolved_id, None
                elif channels == 1:
                    rgb = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
                    return rgb, resolved_id, None
                else:
                    return None, resolved_id, f"Unsupported channel count: {channels}"
            else:
                return None, resolved_id, f"Invalid array dimensions: {arr.shape}"

        return None, image_id or "unknown", f"Unsupported input type: {type(image_input)}"
