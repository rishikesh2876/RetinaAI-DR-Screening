"""DR Classification Agent for RetinaAI Screening Pipeline.

This agent is responsible for:
1. Loading the selected ViT-Tiny checkpoint (vit_tiny_patch16_224.augreg_in21k_ft_in1k).
2. Enforcing quality-gate integration (respecting ImageQualityAgent decisions).
3. Applying the exact verified ViT preprocessing pipeline (resize to 224x224, [-1, 1] normalization).
4. Running inference under torch.inference_mode().
5. Returning 5-class probabilities, predicted grade, and confidence in a structured ClassificationReport.

Strict scope boundaries:
- Does NOT retrain or fine-tune models.
- Does NOT modify checkpoints.
- Does NOT perform CNN inference.
- Does NOT evaluate or touch internal test dataset.
- Does NOT generate Attention Rollout heatmaps or clinical recommendations.
"""

from pathlib import Path
from typing import Union, Optional, Tuple, Dict, Any, List
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torchvision.transforms as T

from src.models.vit_model import RetinaViTTiny, build_vit_tiny, VIT_TINY_MODEL_NAME
from src.preprocessing.image_preprocessing import crop_dark_borders, resize_image
from src.schemas.agent_schemas import (
    ClassificationReport,
    ClassificationStatus,
    QualityReport,
)
from src.utils.constants import (
    DEFAULT_IMAGE_SIZE,
    DARK_BORDER_THRESHOLD,
    DARK_BORDER_PADDING_RATIO,
    NUM_CLASSES,
)
from src.utils.logger import get_logger

logger = get_logger("ClassificationAgent")

# Clinical 5-grade DR severity descriptions
DR_GRADE_DESCRIPTIONS: Dict[int, str] = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}

# Verified ViT Normalization Parameters (Maps [0, 1] to [-1, 1])
VIT_NORMALIZATION_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
VIT_NORMALIZATION_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


class ClassificationError(Exception):
    """Base exception for classification agent errors."""
    pass


class ModelLoadingError(ClassificationError):
    """Raised when checkpoint loading fails or weights are incompatible."""
    pass


class DRClassificationAgent:
    """Specialist agent for Diabetic Retinopathy severity grading using ViT-Tiny.
    
    Attributes:
        checkpoint_path: Path to the trained ViT-Tiny checkpoint.
        device: Target execution device ('cuda' or 'cpu').
        model: Loaded RetinaViTTiny neural network instance.
        model_name: Architecture descriptor.
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = "checkpoints/vit/original/best_model.pth",
        device: Optional[Union[str, torch.device]] = None,
        strict_loading: bool = True,
        auto_load: bool = True,
        model: Optional[nn.Module] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.strict_loading = strict_loading
        self.model_name = VIT_TINY_MODEL_NAME
        self.load_error: Optional[str] = None
        
        # Determine computational device
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Construct verified ViT tensor transformation pipeline
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=VIT_NORMALIZATION_MEAN, std=VIT_NORMALIZATION_STD),
        ])

        # Initialize or inject model
        if model is not None:
            self.model = model
            self.model.to(self.device)
            self.model.eval()
            logger.info("Initialized ClassificationAgent with injected model instance.")
        elif auto_load:
            try:
                self.model = self._load_model(self.checkpoint_path)
            except Exception as e:
                self.model = None
                self.load_error = str(e)
                logger.error(f"Failed to auto-load ViT checkpoint: {e}")
        else:
            self.model = None

    def _load_model(self, checkpoint_path: Union[str, Path]) -> RetinaViTTiny:
        """Instantiates ViT-Tiny and strictly loads weights from checkpoint."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise ModelLoadingError(f"Checkpoint file not found: {path}")

        try:
            # Instantiate architecture without pretrained ImageNet weights
            model = build_vit_tiny(num_classes=NUM_CLASSES, pretrained=False)
            checkpoint = torch.load(str(path), map_location=self.device, weights_only=False)
        except Exception as e:
            raise ModelLoadingError(f"Failed to read checkpoint '{path.name}': {e}") from e

        if "model_state_dict" not in checkpoint:
            raise ModelLoadingError(
                f"Checkpoint '{path.name}' missing required 'model_state_dict' key."
            )

        try:
            # Enforce strict state dict matching
            model.load_state_dict(checkpoint["model_state_dict"], strict=self.strict_loading)
        except Exception as e:
            raise ModelLoadingError(
                f"Incompatible weights in checkpoint '{path.name}': {e}"
            ) from e

        model.to(self.device)
        model.eval()
        logger.info(
            f"Successfully loaded ViT-Tiny model from {path.name} onto {self.device} (eval mode)."
        )
        return model

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Explicitly reloads or switches checkpoint weights."""
        self.checkpoint_path = Path(checkpoint_path)
        self.model = self._load_model(self.checkpoint_path)
        self.load_error = None

    def classify_image(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        quality_report: Optional[QualityReport] = None,
        image_id: Optional[str] = None,
    ) -> ClassificationReport:
        """Performs DR classification on an input image subject to the quality gate.
        
        Args:
            image_input: File path, Path, numpy array, or PIL Image.
            quality_report: Output from ImageQualityAgent (if available).
            image_id: Optional unique identifier. Defaults to filename stem or descriptive string.
            
        Returns:
            ClassificationReport dataclass.
        """
        # Resolve identifier
        resolved_id = image_id
        if resolved_id is None:
            if isinstance(image_input, (str, Path)):
                resolved_id = Path(image_input).stem
            elif quality_report is not None and quality_report.image_id:
                resolved_id = quality_report.image_id
            else:
                resolved_id = "sample_image"

        # -------------------------------------------------------------
        # 1. Quality Gate Verification
        # -------------------------------------------------------------
        if quality_report is not None:
            # Check if quality assessment blocks automated grading
            if not quality_report.continue_automated_grading or quality_report.overall_status in ["REJECT", "INVALID_INPUT"]:
                logger.warning(
                    f"Classification blocked for {resolved_id} due to upstream quality gate: {quality_report.overall_status}"
                )
                return ClassificationReport(
                    image_id=resolved_id,
                    status=ClassificationStatus.BLOCKED_BY_QUALITY.value,
                    predicted_grade=None,
                    predicted_grade_label=None,
                    confidence=None,
                    class_probabilities={},
                    model_name=self.model_name,
                    model_checkpoint=str(self.checkpoint_path),
                    device=str(self.device),
                    quality_status=quality_report.overall_status,
                    quality_warnings=list(quality_report.quality_warnings),
                    error_message=(
                        f"Automated classification blocked by ImageQualityAgent: "
                        f"{quality_report.rejection_reason or 'Image quality criteria not met'}"
                    ),
                )

        # -------------------------------------------------------------
        # 2. Model Availability Check
        # -------------------------------------------------------------
        if self.model is None:
            err_msg = f"Model is not initialized or loaded: {self.load_error or 'Unknown error'}"
            logger.error(err_msg)
            return ClassificationReport(
                image_id=resolved_id,
                status=ClassificationStatus.FAILED_CLASSIFICATION.value,
                predicted_grade=None,
                predicted_grade_label=None,
                confidence=None,
                class_probabilities={},
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                device=str(self.device),
                quality_status=quality_report.overall_status if quality_report else None,
                quality_warnings=list(quality_report.quality_warnings) if quality_report else [],
                error_message=err_msg,
            )

        # -------------------------------------------------------------
        # 3. Input Loading and Preprocessing
        # -------------------------------------------------------------
        tensor, prep_error = self._preprocess_input(image_input)
        if tensor is None:
            return ClassificationReport(
                image_id=resolved_id,
                status=ClassificationStatus.FAILED_CLASSIFICATION.value,
                predicted_grade=None,
                predicted_grade_label=None,
                confidence=None,
                class_probabilities={},
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                device=str(self.device),
                quality_status=quality_report.overall_status if quality_report else None,
                quality_warnings=list(quality_report.quality_warnings) if quality_report else [],
                error_message=f"Image preprocessing failed: {prep_error}",
            )

        # -------------------------------------------------------------
        # 4. Neural Network Inference
        # -------------------------------------------------------------
        try:
            with torch.inference_mode():
                tensor = tensor.to(self.device)
                logits = self.model(tensor)
                
                # Check for invalid numerical output
                if not torch.isfinite(logits).all():
                    raise ValueError("Model produced non-finite logits (NaN or Inf).")

                probs_tensor = torch.softmax(logits, dim=-1)[0]
                probs_np = probs_tensor.detach().cpu().numpy()

        except Exception as e:
            logger.error(f"Inference execution failed for {resolved_id}: {e}")
            return ClassificationReport(
                image_id=resolved_id,
                status=ClassificationStatus.FAILED_CLASSIFICATION.value,
                predicted_grade=None,
                predicted_grade_label=None,
                confidence=None,
                class_probabilities={},
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                device=str(self.device),
                quality_status=quality_report.overall_status if quality_report else None,
                quality_warnings=list(quality_report.quality_warnings) if quality_report else [],
                error_message=f"Model inference failed: {e}",
            )

        # -------------------------------------------------------------
        # 5. Format Structured Prediction Output
        # -------------------------------------------------------------
        predicted_grade = int(np.argmax(probs_np))
        predicted_label = DR_GRADE_DESCRIPTIONS[predicted_grade]
        confidence_pct = round(float(probs_np[predicted_grade]) * 100.0, 4)

        # Build 5-class probability mapping
        class_probs: Dict[str, float] = {
            f"Grade {g} ({DR_GRADE_DESCRIPTIONS[g]})": round(float(probs_np[g]), 6)
            for g in range(NUM_CLASSES)
        }

        # Upstream quality metadata
        q_status = quality_report.overall_status if quality_report else "NOT_ASSESSED"
        q_warnings = list(quality_report.quality_warnings) if quality_report else []

        return ClassificationReport(
            image_id=resolved_id,
            status=ClassificationStatus.SUCCESS.value,
            predicted_grade=predicted_grade,
            predicted_grade_label=predicted_label,
            confidence=confidence_pct,
            class_probabilities=class_probs,
            model_name=self.model_name,
            model_checkpoint=str(self.checkpoint_path),
            device=str(self.device),
            quality_status=q_status,
            quality_warnings=q_warnings,
            error_message=None,
        )

    def _preprocess_input(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
    ) -> Tuple[Optional[torch.Tensor], Optional[str]]:
        """Applies exact verified ViT preprocessing pipeline to raw or processed inputs."""
        try:
            # 1. Ingest input into RGB PIL Image
            if isinstance(image_input, (str, Path)):
                p = Path(image_input)
                if not p.is_file():
                    return None, f"Image file not found: {p}"
                with Image.open(p) as raw:
                    pil_rgb = ImageOps.exif_transpose(raw).convert("RGB")
            elif isinstance(image_input, Image.Image):
                pil_rgb = image_input.convert("RGB")
            elif isinstance(image_input, np.ndarray):
                arr = image_input
                if arr.dtype != np.uint8:
                    if np.issubdtype(arr.dtype, np.floating):
                        if arr.max() <= 1.0 and arr.min() >= 0.0:
                            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                        else:
                            arr = arr.clip(0, 255).astype(np.uint8)
                    else:
                        arr = arr.clip(0, 255).astype(np.uint8)

                if arr.ndim == 2:
                    pil_rgb = Image.fromarray(arr, mode="L").convert("RGB")
                elif arr.ndim == 3:
                    if arr.shape[2] == 3:
                        pil_rgb = Image.fromarray(arr, mode="RGB")
                    elif arr.shape[2] == 4:
                        pil_rgb = Image.fromarray(arr, mode="RGBA").convert("RGB")
                    elif arr.shape[2] == 1:
                        pil_rgb = Image.fromarray(arr[:, :, 0], mode="L").convert("RGB")
                    else:
                        return None, f"Unsupported channel dimension: {arr.shape[2]}"
                else:
                    return None, f"Unsupported array shape: {arr.shape}"
            else:
                return None, f"Unsupported image input type: {type(image_input)}"

            # 2. Ensure target resolution (224x224)
            # If the image is uncropped raw photography (e.g. > 224x224), apply dark border crop
            target_size = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
            if pil_rgb.size != target_size:
                cropped = crop_dark_borders(
                    pil_rgb,
                    threshold=DARK_BORDER_THRESHOLD,
                    padding_ratio=DARK_BORDER_PADDING_RATIO,
                )
                standardized = resize_image(cropped, target_size=target_size)
            else:
                standardized = pil_rgb

            # 3. Apply tensor transform + verified ViT normalization
            tensor = self.transform(standardized)  # Shape: (3, 224, 224)
            tensor = tensor.unsqueeze(0)  # Shape: (1, 3, 224, 224)
            return tensor, None

        except Exception as e:
            return None, str(e)


# Convenient alias
ClassificationAgent = DRClassificationAgent
