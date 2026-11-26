"""Unit tests for DRClassificationAgent in RetinaAI Screening Pipeline.

Covers all 24 required test scenarios across 5 categories:
1. Model loading (Tests 1-5): checkpoint loading, eval mode, strict checking, CUDA/CPU.
2. Preprocessing (Tests 6-9): verified ViT normalization, 224x224 formatting, input polymorphism, error handling.
3. Classification (Tests 10-15): 5 probabilities, finite [0, 1], sum to 1, argmax matching, confidence, grade mapping.
4. Quality gate integration (Tests 16-20): PASS, BORDERLINE with warnings, REJECT, INVALID_INPUT, inference blocking.
5. Failure handling (Tests 21-24): missing checkpoint, incompatible checkpoint, inference exception, non-finite logits.
"""

from pathlib import Path
import tempfile
from unittest.mock import MagicMock
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.agents import DRClassificationAgent, ImageQualityAgent
from src.agents.classification_agent import (
    ClassificationError,
    ModelLoadingError,
    DR_GRADE_DESCRIPTIONS,
    VIT_NORMALIZATION_MEAN,
    VIT_NORMALIZATION_STD,
)
from src.schemas import (
    ClassificationReport,
    ClassificationStatus,
    QualityReport,
    OverallQualityStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "vit" / "original" / "best_model.pth"


@pytest.fixture(scope="module")
def default_classification_agent() -> DRClassificationAgent:
    """Fixture providing loaded DRClassificationAgent with default checkpoint."""
    assert CHECKPOINT_PATH.exists(), f"Selected checkpoint missing: {CHECKPOINT_PATH}"
    return DRClassificationAgent(checkpoint_path=CHECKPOINT_PATH)


@pytest.fixture(scope="module")
def synthetic_retinal_image() -> Image.Image:
    """Provides a synthetic retinal-like 224x224 RGB image for testing without test split."""
    # Red-orange fundus background with simulated vascular arc
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :] = [140, 60, 20]
    # Add a brighter optic disc patch
    arr[90:130, 60:100] = [210, 160, 70]
    return Image.fromarray(arr, mode="RGB")


# =========================================================================
# Category 1: Model Loading (Tests 1 - 5)
# =========================================================================

def test_1_checkpoint_loads_successfully(default_classification_agent):
    """Test 1: Correct checkpoint loads successfully and model instance is created."""
    assert default_classification_agent.model is not None
    assert isinstance(default_classification_agent.model, nn.Module)
    assert default_classification_agent.load_error is None


def test_2_model_enters_eval_mode(default_classification_agent):
    """Test 2: Model is strictly configured in evaluation mode."""
    assert default_classification_agent.model.training is False


def test_3_strict_checkpoint_compatibility():
    """Test 3: Strict checkpoint compatibility is enforced; invalid keys raise ModelLoadingError."""
    # Create an incompatible dummy checkpoint missing required ViT blocks
    with tempfile.NamedTemporaryFile("wb", suffix=".pth", delete=False) as f:
        incompatible_payload = {
            "model_state_dict": {"unrelated_layer.weight": torch.randn(5, 5)},
        }
        torch.save(incompatible_payload, f.name)
        incompat_path = Path(f.name)

    try:
        agent = DRClassificationAgent(checkpoint_path=incompat_path, auto_load=False, strict_loading=True)
        with pytest.raises(ModelLoadingError):
            agent._load_model(incompat_path)
    finally:
        incompat_path.unlink(missing_ok=True)


def test_4_cuda_used_when_available(default_classification_agent):
    """Test 4: CUDA device is selected when available, matching host capabilities."""
    if torch.cuda.is_available():
        assert default_classification_agent.device.type == "cuda"
    else:
        assert default_classification_agent.device.type == "cpu"


def test_5_cpu_fallback_works():
    """Test 5: Explicit CPU configuration loads and executes cleanly."""
    cpu_agent = DRClassificationAgent(checkpoint_path=CHECKPOINT_PATH, device="cpu")
    assert cpu_agent.device.type == "cpu"
    # Ensure model parameters are actually on CPU
    for p in cpu_agent.model.parameters():
        assert p.device.type == "cpu"
        break


# =========================================================================
# Category 2: Preprocessing (Tests 6 - 9)
# =========================================================================

def test_6_verified_vit_normalization_parameters():
    """Test 6: Preprocessing normalization exactly matches verified ViT training pipeline (0.5, 0.5, 0.5)."""
    assert VIT_NORMALIZATION_MEAN == (0.5, 0.5, 0.5)
    assert VIT_NORMALIZATION_STD == (0.5, 0.5, 0.5)

    agent = DRClassificationAgent(checkpoint_path=CHECKPOINT_PATH, auto_load=False)
    # Check Normalize transform in agent.transform
    norm_step = None
    for t in agent.transform.transforms:
        if isinstance(t, torch.nn.Module) and hasattr(t, "mean"):
            norm_step = t
            break
        elif hasattr(t, "mean"):
            norm_step = t
            break
    assert norm_step is not None
    assert tuple(norm_step.mean) == (0.5, 0.5, 0.5)
    assert tuple(norm_step.std) == (0.5, 0.5, 0.5)


def test_7_input_dimensions_standardized_to_224(default_classification_agent):
    """Test 7: Arbitrary non-224 input dimensions are preprocessed to exact (1, 3, 224, 224) tensor."""
    # Test large rectangular image
    large_img = np.ones((640, 480, 3), dtype=np.uint8) * 120
    tensor, err = default_classification_agent._preprocess_input(large_img)
    assert err is None
    assert tensor is not None
    assert tensor.shape == (1, 3, 224, 224)


def test_8_multi_modal_input_formats(default_classification_agent, synthetic_retinal_image):
    """Test 8: Supported input formats (Path, str, PIL Image, numpy RGB, RGBA, Grayscale) preprocess cleanly."""
    # 1. PIL Image
    t1, e1 = default_classification_agent._preprocess_input(synthetic_retinal_image)
    assert e1 is None and t1.shape == (1, 3, 224, 224)

    # 2. Numpy RGB
    rgb_arr = np.array(synthetic_retinal_image)
    t2, e2 = default_classification_agent._preprocess_input(rgb_arr)
    assert e2 is None and t2.shape == (1, 3, 224, 224)

    # 3. Numpy RGBA
    rgba_arr = np.dstack([rgb_arr, np.full((224, 224), 255, dtype=np.uint8)])
    t3, e3 = default_classification_agent._preprocess_input(rgba_arr)
    assert e3 is None and t3.shape == (1, 3, 224, 224)

    # 4. Numpy Grayscale
    gray_arr = rgb_arr[:, :, 1]
    t4, e4 = default_classification_agent._preprocess_input(gray_arr)
    assert e4 is None and t4.shape == (1, 3, 224, 224)


def test_9_invalid_inputs_return_structured_error(default_classification_agent):
    """Test 9: Invalid inputs (missing file, non-image) produce structured failure without crashing."""
    rep = default_classification_agent.classify_image("nonexistent_retina_image.png")
    assert rep.status == ClassificationStatus.FAILED_CLASSIFICATION.value
    assert rep.predicted_grade is None
    assert rep.confidence is None
    assert rep.error_message is not None
    assert "not found" in rep.error_message or "failed" in rep.error_message


# =========================================================================
# Category 3: Classification Output (Tests 10 - 15)
# =========================================================================

def test_10_output_contains_exactly_five_probabilities(default_classification_agent, synthetic_retinal_image):
    """Test 10: Model output returns exactly 5 class probability entries."""
    rep = default_classification_agent.classify_image(synthetic_retinal_image)
    assert rep.status == ClassificationStatus.SUCCESS.value
    assert len(rep.class_probabilities) == 5


def test_11_probabilities_are_finite_and_bounded(default_classification_agent, synthetic_retinal_image):
    """Test 11: All class probabilities are finite and strictly bounded within [0, 1]."""
    rep = default_classification_agent.classify_image(synthetic_retinal_image)
    for k, p in rep.class_probabilities.items():
        assert np.isfinite(p), f"Probability for {k} is not finite: {p}"
        assert 0.0 <= p <= 1.0, f"Probability for {k} out of bounds: {p}"


def test_12_probabilities_sum_to_approximately_one(default_classification_agent, synthetic_retinal_image):
    """Test 12: The sum of the 5 class probabilities equals 1.0 (within float tolerance)."""
    rep = default_classification_agent.classify_image(synthetic_retinal_image)
    total_prob = sum(rep.class_probabilities.values())
    assert total_prob == pytest.approx(1.0, abs=1e-3)


def test_13_predicted_grade_matches_highest_probability(default_classification_agent, synthetic_retinal_image):
    """Test 13: Predicted grade matches the argmax of the 5 probability values."""
    rep = default_classification_agent.classify_image(synthetic_retinal_image)
    prob_values = list(rep.class_probabilities.values())
    max_idx = int(np.argmax(prob_values))
    assert rep.predicted_grade == max_idx


def test_14_confidence_matches_maximum_class_probability(default_classification_agent, synthetic_retinal_image):
    """Test 14: Confidence percentage matches the maximum class probability."""
    rep = default_classification_agent.classify_image(synthetic_retinal_image)
    max_prob = max(rep.class_probabilities.values())
    # Confidence is percentage: max_prob * 100
    assert rep.confidence == pytest.approx(max_prob * 100.0, abs=1e-2)
    assert rep.confidence_score == pytest.approx(max_prob, abs=1e-4)


def test_15_grade_descriptions_match_verified_class_mapping(default_classification_agent, synthetic_retinal_image):
    """Test 15: Predicted grade description matches the verified clinical severity definitions."""
    rep = default_classification_agent.classify_image(synthetic_retinal_image)
    expected_label = DR_GRADE_DESCRIPTIONS[rep.predicted_grade]
    assert rep.predicted_grade_label == expected_label
    assert rep.predicted_label == expected_label


# =========================================================================
# Category 4: Quality Gate Integration (Tests 16 - 20)
# =========================================================================

def test_16_quality_pass_permits_classification(default_classification_agent, synthetic_retinal_image):
    """Test 16: Upstream PASS status allows classification to execute normally."""
    q_rep = QualityReport(
        image_id="img_pass_01",
        blur_variance=45.0,
        blur_status="SHARP",
        mean_retinal_intensity=80.0,
        exposure_status="NORMAL_EXPOSURE",
        overall_status="PASS",
        continue_automated_grading=True,
        quality_warnings=[],
        rejection_reason=None,
    )
    c_rep = default_classification_agent.classify_image(synthetic_retinal_image, quality_report=q_rep)
    assert c_rep.status == ClassificationStatus.SUCCESS.value
    assert c_rep.predicted_grade in [0, 1, 2, 3, 4]
    assert c_rep.quality_status == "PASS"
    assert c_rep.quality_warnings == []


def test_17_quality_borderline_permits_classification_and_preserves_warnings(
    default_classification_agent, synthetic_retinal_image
):
    """Test 17: Upstream BORDERLINE status permits classification and propagates warnings."""
    warning_text = "Borderline blur detected (variance: 18.5). Diagnostic caution advised."
    q_rep = QualityReport(
        image_id="img_borderline_01",
        blur_variance=18.5,
        blur_status="BORDERLINE_BLUR",
        mean_retinal_intensity=80.0,
        exposure_status="NORMAL_EXPOSURE",
        overall_status="BORDERLINE",
        continue_automated_grading=True,
        quality_warnings=[warning_text],
        rejection_reason=None,
    )
    c_rep = default_classification_agent.classify_image(synthetic_retinal_image, quality_report=q_rep)
    assert c_rep.status == ClassificationStatus.SUCCESS.value
    assert c_rep.predicted_grade in [0, 1, 2, 3, 4]
    assert c_rep.quality_status == "BORDERLINE"
    assert warning_text in c_rep.quality_warnings


def test_18_quality_reject_blocks_classification(default_classification_agent, synthetic_retinal_image):
    """Test 18: Upstream REJECT status blocks classification with structured result."""
    q_rep = QualityReport(
        image_id="img_reject_01",
        blur_variance=3.2,
        blur_status="EXCESSIVE_BLUR",
        mean_retinal_intensity=80.0,
        exposure_status="NORMAL_EXPOSURE",
        overall_status="REJECT",
        continue_automated_grading=False,
        quality_warnings=[],
        rejection_reason="Excessive blur detected (variance: 3.2 < 5.0)",
    )
    c_rep = default_classification_agent.classify_image(synthetic_retinal_image, quality_report=q_rep)
    assert c_rep.status == ClassificationStatus.BLOCKED_BY_QUALITY.value
    assert c_rep.predicted_grade is None
    assert c_rep.confidence is None
    assert c_rep.class_probabilities == {}
    assert "ImageQualityAgent" in c_rep.error_message


def test_19_quality_invalid_input_blocks_classification(default_classification_agent, synthetic_retinal_image):
    """Test 19: Upstream INVALID_INPUT status blocks classification with structured result."""
    q_rep = QualityReport(
        image_id="img_invalid_01",
        blur_variance=None,
        blur_status="INVALID_INPUT",
        mean_retinal_intensity=None,
        exposure_status="INVALID_INPUT",
        overall_status="INVALID_INPUT",
        continue_automated_grading=False,
        quality_warnings=[],
        rejection_reason="Resolution below 224x224",
    )
    c_rep = default_classification_agent.classify_image(synthetic_retinal_image, quality_report=q_rep)
    assert c_rep.status == ClassificationStatus.BLOCKED_BY_QUALITY.value
    assert c_rep.predicted_grade is None
    assert c_rep.confidence is None


def test_20_blocked_image_does_not_trigger_model_inference(synthetic_retinal_image):
    """Test 20: A blocked quality report never invokes the underlying model forward pass."""
    mock_model = MagicMock(spec=nn.Module)
    agent = DRClassificationAgent(model=mock_model, auto_load=False)

    q_rep = QualityReport(
        image_id="img_blocked",
        blur_variance=1.0,
        blur_status="EXCESSIVE_BLUR",
        mean_retinal_intensity=10.0,
        exposure_status="SEVERELY_UNDEREXPOSED",
        overall_status="REJECT",
        continue_automated_grading=False,
        quality_warnings=[],
        rejection_reason="Unusable image quality",
    )

    rep = agent.classify_image(synthetic_retinal_image, quality_report=q_rep)
    assert rep.status == ClassificationStatus.BLOCKED_BY_QUALITY.value
    # Verify forward pass was never called
    mock_model.assert_not_called()


# =========================================================================
# Category 5: Failure Handling (Tests 21 - 24)
# =========================================================================

def test_21_missing_checkpoint_produces_structured_error():
    """Test 21: A missing checkpoint file path produces a structured ModelLoadingError."""
    agent = DRClassificationAgent(
        checkpoint_path="nonexistent_checkpoint_path.pth",
        auto_load=True,
    )
    assert agent.model is None
    assert agent.load_error is not None
    # Calling classify_image returns structured FAILED_CLASSIFICATION
    synth = np.ones((224, 224, 3), dtype=np.uint8) * 100
    rep = agent.classify_image(synth)
    assert rep.status == ClassificationStatus.FAILED_CLASSIFICATION.value
    assert "not initialized" in rep.error_message


def test_22_incompatible_checkpoint_produces_structured_error():
    """Test 22: Incompatible model weights raise ModelLoadingError when load_checkpoint is called."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pth", delete=False) as f:
        corrupt_ckpt = {"model_state_dict": {"head.weight": torch.randn(10, 10)}}
        torch.save(corrupt_ckpt, f.name)
        corrupt_path = Path(f.name)

    try:
        agent = DRClassificationAgent(checkpoint_path=corrupt_path, auto_load=False)
        with pytest.raises(ModelLoadingError):
            agent.load_checkpoint(corrupt_path)
    finally:
        corrupt_path.unlink(missing_ok=True)


def test_23_inference_failure_produces_structured_error(synthetic_retinal_image):
    """Test 23: An inference exception during forward pass is safely captured in ClassificationReport."""
    mock_model = MagicMock(spec=nn.Module)
    # Simulate a CUDA or forward-pass runtime crash
    mock_model.side_effect = RuntimeError("CUDA out of memory during matrix multiplication")
    agent = DRClassificationAgent(model=mock_model, auto_load=False)

    rep = agent.classify_image(synthetic_retinal_image)
    assert rep.status == ClassificationStatus.FAILED_CLASSIFICATION.value
    assert rep.predicted_grade is None
    assert "Model inference failed" in rep.error_message


def test_24_invalid_model_output_handled_safely(synthetic_retinal_image):
    """Test 24: Model emitting NaN or Inf logits is detected and handled safely without crashing."""
    mock_model = MagicMock(spec=nn.Module)
    # Emits NaN logits
    mock_model.return_value = torch.tensor([[float("nan"), 0.1, 0.2, 0.3, 0.4]])
    agent = DRClassificationAgent(model=mock_model, auto_load=False)

    rep = agent.classify_image(synthetic_retinal_image)
    assert rep.status == ClassificationStatus.FAILED_CLASSIFICATION.value
    assert rep.predicted_grade is None
    assert "non-finite logits" in rep.error_message
