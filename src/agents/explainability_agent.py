"""Explainability Agent for RetinaAI Screening Pipeline.

This agent is responsible for:
1. Verifying that DR classification succeeded before generating explanations.
2. Reusing the verified Attention Rollout implementation (Milestone 6) without alteration.
3. Applying the verified ViT preprocessing pipeline (resize to 224x224, [-1, 1] normalization).
4. Generating the 14x14 attention rollout grid, bicubic heatmap, and JET overlay.
5. Saving artifacts in `outputs/agentic/explanations/individual/<image_id>/`.
6. Returning a structured ExplanationReport.

Strict scope boundaries:
- Does NOT perform DR classification or change the predicted grade/confidence.
- Does NOT claim attention maps represent clinical lesion locations or causal medical proof.
- Explainability failure is non-critical: returns FAILED_EXPLANATION without altering the classification.
"""

import json
from pathlib import Path
from typing import Union, Optional, Tuple, Dict, Any
import numpy as np
import cv2
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torchvision.transforms as T

from src.explainability.attention_visualization import AttentionRollout
from src.models.model_loader import load_trained_vit
from src.models.vit_model import VIT_TINY_MODEL_NAME
from src.preprocessing.image_preprocessing import crop_dark_borders, resize_image
from src.schemas.agent_schemas import (
    ClassificationReport,
    ClassificationStatus,
    ExplanationReport,
    ExplanationStatus,
)
from src.utils.constants import (
    DEFAULT_IMAGE_SIZE,
    DARK_BORDER_THRESHOLD,
    DARK_BORDER_PADDING_RATIO,
)
from src.utils.logger import get_logger

logger = get_logger("ExplainabilityAgent")

VIT_NORMALIZATION_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
VIT_NORMALIZATION_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


class ExplainabilityAgent:
    """Specialist agent for visual model explainability using Attention Rollout.
    
    Attributes:
        checkpoint_path: Path to the trained ViT-Tiny model weights.
        device: Computational device ('cuda' or 'cpu').
        output_dir: Base directory for saving agentic explanation visualizations.
        alpha: Blending opacity for the attention heatmap overlay (default: 0.55).
        colormap: OpenCV colormap enum for the heatmap (default: cv2.COLORMAP_JET).
        rollout: Verified AttentionRollout instance.
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = "checkpoints/vit/original/best_model.pth",
        device: Optional[Union[str, torch.device]] = None,
        output_dir: Union[str, Path] = "outputs/agentic/explanations",
        alpha: float = 0.55,
        colormap: int = cv2.COLORMAP_JET,
        model: Optional[nn.Module] = None,
        rollout: Optional[AttentionRollout] = None,
        auto_load: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.output_dir = Path(output_dir)
        self.alpha = alpha
        self.colormap = colormap
        self.model_name = VIT_TINY_MODEL_NAME
        self.load_error: Optional[str] = None

        # Determine computational device
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Tensor transformation
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=VIT_NORMALIZATION_MEAN, std=VIT_NORMALIZATION_STD),
        ])

        # Initialize AttentionRollout
        if rollout is not None:
            self.rollout = rollout
            self.model = getattr(rollout, "model", None)
            logger.info("Initialized ExplainabilityAgent with injected AttentionRollout instance.")
        elif model is not None:
            self.model = model
            self.model.to(self.device)
            self.model.eval()
            self.rollout = AttentionRollout(
                self.model,
                device=self.device,
                head_fusion="mean",
                discard_ratio=0.0,
            )
            logger.info("Initialized ExplainabilityAgent with injected model instance.")
        elif auto_load:
            try:
                self.model = self._load_model(self.checkpoint_path)
                self.rollout = AttentionRollout(
                    self.model,
                    device=self.device,
                    head_fusion="mean",
                    discard_ratio=0.0,
                )
            except Exception as e:
                self.model = None
                self.rollout = None
                self.load_error = str(e)
                logger.error(f"Failed to auto-load model for ExplainabilityAgent: {e}")
        else:
            self.model = None
            self.rollout = None

    def _load_model(self, checkpoint_path: Union[str, Path]) -> nn.Module:
        """Loads the ViT-Tiny model from checkpoint strictly in evaluation mode."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")

        model = load_trained_vit(path, device=self.device)
        model.eval()
        logger.info(f"Loaded ViT-Tiny model for explainability from {path.name} onto {self.device}.")
        return model

    def generate_explanation(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
        classification_report: ClassificationReport,
        image_id: Optional[str] = None,
    ) -> ExplanationReport:
        """Generates Attention Rollout visualizations for an accepted classification result.
        
        Args:
            image_input: Input fundus photograph (Path, str, PIL Image, numpy array).
            classification_report: Structured report produced by DRClassificationAgent.
            image_id: Optional identifier. Defaults to classification_report.image_id.
            
        Returns:
            ExplanationReport dataclass.
        """
        # Resolve image identifier
        resolved_id = image_id
        if resolved_id is None:
            if classification_report is not None and classification_report.image_id:
                resolved_id = classification_report.image_id
            elif isinstance(image_input, (str, Path)):
                resolved_id = Path(image_input).stem
            else:
                resolved_id = "sample_explanation"

        # -----------------------------------------------------------------
        # 1. Classification Prerequisite Verification
        # -----------------------------------------------------------------
        if classification_report is None or classification_report.status != ClassificationStatus.SUCCESS.value:
            c_status = classification_report.status if classification_report else "MISSING"
            logger.warning(
                f"Explanation generation blocked for {resolved_id}: Classification status is '{c_status}' (expected SUCCESS)."
            )
            return ExplanationReport(
                image_id=resolved_id,
                status=ExplanationStatus.BLOCKED_BY_CLASSIFICATION.value,
                predicted_grade=classification_report.predicted_grade if classification_report else None,
                predicted_grade_label=classification_report.predicted_grade_label if classification_report else None,
                confidence=classification_report.confidence if classification_report else None,
                attention_map_path=None,
                heatmap_path=None,
                overlay_path=None,
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                method="Attention Rollout",
                execution_device=str(self.device),
                error_message=(
                    f"Explanation generation blocked: Classification did not succeed "
                    f"(status='{c_status}'). Upstream error: {classification_report.error_message if classification_report else 'No classification provided'}."
                ),
            )

        # -----------------------------------------------------------------
        # 2. Check Rollout Initialized
        # -----------------------------------------------------------------
        if self.rollout is None:
            err_msg = f"AttentionRollout module is not initialized: {self.load_error or 'Unknown error'}"
            logger.error(err_msg)
            return ExplanationReport(
                image_id=resolved_id,
                status=ExplanationStatus.FAILED_EXPLANATION.value,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence=classification_report.confidence,
                attention_map_path=None,
                heatmap_path=None,
                overlay_path=None,
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                method="Attention Rollout",
                execution_device=str(self.device),
                error_message=err_msg,
            )

        # -----------------------------------------------------------------
        # 3. Preprocess Input Image
        # -----------------------------------------------------------------
        orig_rgb, tensor, prep_error = self._preprocess_input(image_input)
        if prep_error is not None:
            logger.error(f"Explanation preprocessing failed for {resolved_id}: {prep_error}")
            return ExplanationReport(
                image_id=resolved_id,
                status=ExplanationStatus.FAILED_EXPLANATION.value,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence=classification_report.confidence,
                attention_map_path=None,
                heatmap_path=None,
                overlay_path=None,
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                method="Attention Rollout",
                execution_device=str(self.device),
                error_message=f"Preprocessing failed: {prep_error}",
            )

        # -----------------------------------------------------------------
        # 4. Generate Attention Rollout & Heatmap Overlay
        # -----------------------------------------------------------------
        try:
            # Extract attention maps
            _, attns = self.rollout.get_attention_maps(tensor)
            
            # Compute layer-wise rollout to obtain normalized 14x14 attention grid
            grid_14x14 = self.rollout.compute_rollout(attns)  # Shape (14, 14), values in [0, 1]

            # Upsample 14x14 grid to 224x224 using bicubic interpolation
            heatmap_2d = self.rollout.generate_heatmap(grid_14x14, target_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))

            # Apply OpenCV JET colormap
            heatmap_rgb = self.rollout.create_color_heatmap(heatmap_2d, colormap=self.colormap)

            # Blend with original unnormalized 224x224 RGB image
            overlay_rgb = self.rollout.overlay_heatmap(orig_rgb, heatmap_rgb, alpha=self.alpha)

        except Exception as e:
            logger.error(f"Attention Rollout calculation failed for {resolved_id}: {e}")
            return ExplanationReport(
                image_id=resolved_id,
                status=ExplanationStatus.FAILED_EXPLANATION.value,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence=classification_report.confidence,
                attention_map_path=None,
                heatmap_path=None,
                overlay_path=None,
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                method="Attention Rollout",
                execution_device=str(self.device),
                error_message=f"Attention Rollout calculation failed: {e}",
            )

        # -----------------------------------------------------------------
        # 5. Save Artifacts in Dedicated Directory
        # -----------------------------------------------------------------
        try:
            target_subfolder = self.output_dir / "individual" / resolved_id
            target_subfolder.mkdir(parents=True, exist_ok=True)

            orig_path = target_subfolder / "original.png"
            attn_path = target_subfolder / "attention_map.png"
            heat_path = target_subfolder / "heatmap.png"
            over_path = target_subfolder / "overlay.png"

            # 1. Save original standardized RGB
            Image.fromarray(orig_rgb).save(orig_path)

            # 2. Save 14x14 attention grid (scaled to 224x224 with nearest-neighbor for patch clarity)
            attn_grid_uint8 = np.uint8(255.0 * np.clip(grid_14x14, 0.0, 1.0))
            Image.fromarray(attn_grid_uint8, mode="L").resize(
                (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
                Image.Resampling.NEAREST,
            ).save(attn_path)

            # 3. Save color heatmap
            Image.fromarray(heatmap_rgb).save(heat_path)

            # 4. Save overlay
            Image.fromarray(overlay_rgb).save(over_path)

            # 5. Update metadata ledger
            self._update_metadata(
                resolved_id=resolved_id,
                classification_report=classification_report,
                saved_paths={
                    "original": str(orig_path),
                    "attention_map": str(attn_path),
                    "heatmap": str(heat_path),
                    "overlay": str(over_path),
                },
                grid_stats={
                    "min": float(grid_14x14.min()),
                    "max": float(grid_14x14.max()),
                    "mean": float(grid_14x14.mean()),
                },
            )

        except Exception as e:
            logger.error(f"Failed to save explanation artifacts for {resolved_id}: {e}")
            return ExplanationReport(
                image_id=resolved_id,
                status=ExplanationStatus.FAILED_EXPLANATION.value,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence=classification_report.confidence,
                attention_map_path=None,
                heatmap_path=None,
                overlay_path=None,
                model_name=self.model_name,
                model_checkpoint=str(self.checkpoint_path),
                method="Attention Rollout",
                execution_device=str(self.device),
                error_message=f"Artifact persistence failed: {e}",
            )

        # -----------------------------------------------------------------
        # 6. Return Structured ExplanationReport
        # -----------------------------------------------------------------
        return ExplanationReport(
            image_id=resolved_id,
            status=ExplanationStatus.SUCCESS.value,
            predicted_grade=classification_report.predicted_grade,
            predicted_grade_label=classification_report.predicted_grade_label,
            confidence=classification_report.confidence,
            attention_map_path=str(attn_path),
            heatmap_path=str(heat_path),
            overlay_path=str(over_path),
            model_name=self.model_name,
            model_checkpoint=str(self.checkpoint_path),
            method="Attention Rollout",
            execution_device=str(self.device),
            error_message=None,
        )

    def _preprocess_input(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
    ) -> Tuple[Optional[np.ndarray], Optional[torch.Tensor], Optional[str]]:
        """Preprocesses input into unnormalized uint8 RGB array and normalized tensor."""
        try:
            if isinstance(image_input, (str, Path)):
                p = Path(image_input)
                if not p.is_file():
                    return None, None, f"Image file not found: {p}"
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
                        return None, None, f"Unsupported channel dimension: {arr.shape[2]}"
                else:
                    return None, None, f"Unsupported array shape: {arr.shape}"
            else:
                return None, None, f"Unsupported image input type: {type(image_input)}"

            # Standardize resolution (crop dark borders if raw)
            target_size = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
            if pil_rgb.size != target_size:
                cropped = crop_dark_borders(
                    pil_rgb,
                    threshold=DARK_BORDER_THRESHOLD,
                    padding_ratio=DARK_BORDER_PADDING_RATIO,
                )
                standardized_pil = resize_image(cropped, target_size=target_size)
            else:
                standardized_pil = pil_rgb

            orig_rgb = np.array(standardized_pil, dtype=np.uint8)
            tensor = self.transform(standardized_pil).unsqueeze(0)  # Shape (1, 3, 224, 224)
            return orig_rgb, tensor, None

        except Exception as e:
            return None, None, str(e)

    def _update_metadata(
        self,
        resolved_id: str,
        classification_report: ClassificationReport,
        saved_paths: Dict[str, str],
        grid_stats: Dict[str, float],
    ) -> None:
        """Appends or updates explanation record in explanation_metadata.json."""
        meta_file = self.output_dir / "explanation_metadata.json"
        data = {
            "agent": "ExplainabilityAgent",
            "method": "Attention Rollout",
            "model_architecture": self.model_name,
            "checkpoint_path": str(self.checkpoint_path),
            "records": {},
        }
        if meta_file.exists():
            try:
                with open(meta_file, "r") as f:
                    data = json.load(f)
            except Exception:
                pass

        if "records" not in data:
            data["records"] = {}

        data["records"][resolved_id] = {
            "image_id": resolved_id,
            "predicted_grade": classification_report.predicted_grade,
            "predicted_grade_label": classification_report.predicted_grade_label,
            "confidence": classification_report.confidence,
            "saved_files": saved_paths,
            "attention_stats": grid_stats,
            "technical_parameters": {
                "head_fusion": "mean",
                "residual_weight": 0.5,
                "discard_ratio": 0.0,
                "colormap": "cv2.COLORMAP_JET",
                "overlay_alpha": self.alpha,
            },
        }

        with open(meta_file, "w") as f:
            json.dump(data, f, indent=2)
