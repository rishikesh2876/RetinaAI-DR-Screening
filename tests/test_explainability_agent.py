"""Unit tests for ExplainabilityAgent in RetinaAI Screening Pipeline.

Covers all 21 required test scenarios across 4 categories:
1. Classification prerequisite (Tests 1-4): SUCCESS permits, BLOCKED/FAILED blocks, AttentionRollout not invoked when blocked.
2. Model and preprocessing (Tests 5-10): Checkpoint loading, eval mode, 224x224 shape, (0.5, 0.5, 0.5) normalization, input polymorphism, invalid inputs.
3. Attention Rollout (Tests 11-16): Existing AttentionRollout called, 14x14 grid resolution, 224x224 heatmap, valid overlay, output files exist & readable, paths recorded.
4. Failure handling (Tests 17-21): Missing checkpoint, AttentionRollout exception, heatmap generation exception, file-writing exception, classification report preservation.
"""

from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.agents import ExplainabilityAgent
from src.agents.explainability_agent import (
    VIT_NORMALIZATION_MEAN,
    VIT_NORMALIZATION_STD,
)
from src.explainability.attention_visualization import AttentionRollout
from src.schemas import (
    ClassificationReport,
    ClassificationStatus,
    ExplanationReport,
    ExplanationStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "vit" / "original" / "best_model.pth"


@pytest.fixture(scope="module")
def default_agent(tmp_path_factory) -> ExplainabilityAgent:
    """Fixture providing loaded ExplainabilityAgent with dedicated test output directory."""
    assert CHECKPOINT_PATH.exists(), f"Selected checkpoint missing: {CHECKPOINT_PATH}"
    temp_dir = tmp_path_factory.mktemp("agentic_explanations")
    return ExplainabilityAgent(checkpoint_path=CHECKPOINT_PATH, output_dir=temp_dir)


@pytest.fixture(scope="module")
def synthetic_retinal_image() -> Image.Image:
    """Provides a synthetic retinal-like 224x224 RGB image for testing."""
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :] = [140, 60, 20]
    arr[90:130, 60:100] = [210, 160, 70]
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def successful_classification_report() -> ClassificationReport:
    """Provides a mock successful ClassificationReport."""
    return ClassificationReport(
        image_id="test_exp_sample",
        status=ClassificationStatus.SUCCESS.value,
        predicted_grade=2,
        predicted_grade_label="Moderate NPDR",
        confidence=88.42,
        class_probabilities={
            "Grade 0 (No DR)": 0.01,
            "Grade 1 (Mild NPDR)": 0.05,
            "Grade 2 (Moderate NPDR)": 0.8842,
            "Grade 3 (Severe NPDR)": 0.04,
            "Grade 4 (Proliferative DR)": 0.0158,
        },
        model_name="vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        model_checkpoint=str(CHECKPOINT_PATH),
        device="cuda" if torch.cuda.is_available() else "cpu",
        quality_status="PASS",
    )


# =========================================================================
# Category 1: Classification Prerequisite (Tests 1 - 4)
# =========================================================================

def test_1_success_classification_permits_explanation(
    default_agent, synthetic_retinal_image, successful_classification_report
):
    """Test 1: SUCCESS classification permits explanation generation."""
    rep = default_agent.generate_explanation(
        synthetic_retinal_image,
        successful_classification_report,
    )
    assert rep.status == ExplanationStatus.SUCCESS.value
    assert rep.predicted_grade == 2
    assert rep.predicted_grade_label == "Moderate NPDR"
    assert rep.confidence == 88.42
    assert rep.error_message is None


def test_2_blocked_by_quality_blocks_explanation(
    default_agent, synthetic_retinal_image
):
    """Test 2: BLOCKED_BY_QUALITY classification blocks explanation generation."""
    blocked_c_rep = ClassificationReport(
        image_id="img_blocked_qual",
        status=ClassificationStatus.BLOCKED_BY_QUALITY.value,
        predicted_grade=None,
        predicted_grade_label=None,
        confidence=None,
        error_message="Image rejected by quality gate",
    )
    rep = default_agent.generate_explanation(synthetic_retinal_image, blocked_c_rep)
    assert rep.status == ExplanationStatus.BLOCKED_BY_CLASSIFICATION.value
    assert rep.attention_map_path is None
    assert rep.heatmap_path is None
    assert rep.overlay_path is None
    assert "did not succeed" in rep.error_message


def test_3_failed_classification_blocks_explanation(
    default_agent, synthetic_retinal_image
):
    """Test 3: FAILED_CLASSIFICATION blocks explanation generation."""
    failed_c_rep = ClassificationReport(
        image_id="img_failed_class",
        status=ClassificationStatus.FAILED_CLASSIFICATION.value,
        predicted_grade=None,
        predicted_grade_label=None,
        confidence=None,
        error_message="Preprocessing failed",
    )
    rep = default_agent.generate_explanation(synthetic_retinal_image, failed_c_rep)
    assert rep.status == ExplanationStatus.BLOCKED_BY_CLASSIFICATION.value
    assert rep.attention_map_path is None
    assert rep.heatmap_path is None
    assert rep.overlay_path is None


def test_4_blocked_classification_does_not_invoke_attention_rollout(
    synthetic_retinal_image,
):
    """Test 4: Blocked classification does not invoke AttentionRollout."""
    mock_rollout = MagicMock()
    agent = ExplainabilityAgent(rollout=mock_rollout, auto_load=False)

    blocked_c_rep = ClassificationReport(
        image_id="img_blocked",
        status=ClassificationStatus.BLOCKED_BY_QUALITY.value,
        error_message="Quality rejected",
    )

    rep = agent.generate_explanation(synthetic_retinal_image, blocked_c_rep)
    assert rep.status == ExplanationStatus.BLOCKED_BY_CLASSIFICATION.value
    # Attention rollout must never be called
    mock_rollout.get_attention_maps.assert_not_called()
    mock_rollout.compute_rollout.assert_not_called()


# =========================================================================
# Category 2: Model and Preprocessing (Tests 5 - 10)
# =========================================================================

def test_5_correct_checkpoint_loaded(default_agent):
    """Test 5: Correct selected checkpoint is loaded into model."""
    assert default_agent.model is not None
    assert default_agent.rollout is not None
    assert default_agent.load_error is None
    assert len(default_agent.rollout.blocks) == 12


def test_6_model_in_evaluation_mode(default_agent):
    """Test 6: Model is in evaluation mode."""
    assert default_agent.model.training is False


def test_7_correct_224_input_shape(default_agent):
    """Test 7: Arbitrary non-224 dimensions are standardized to 224x224."""
    large_img = np.ones((640, 480, 3), dtype=np.uint8) * 128
    orig_rgb, tensor, err = default_agent._preprocess_input(large_img)
    assert err is None
    assert orig_rgb.shape == (224, 224, 3)
    assert tensor.shape == (1, 3, 224, 224)


def test_8_verified_normalization_used():
    """Test 8: Verified normalization (0.5, 0.5, 0.5) is strictly used."""
    assert VIT_NORMALIZATION_MEAN == (0.5, 0.5, 0.5)
    assert VIT_NORMALIZATION_STD == (0.5, 0.5, 0.5)

    agent = ExplainabilityAgent(checkpoint_path=CHECKPOINT_PATH, auto_load=False)
    norm_op = None
    for t in agent.transform.transforms:
        if hasattr(t, "mean") and hasattr(t, "std"):
            norm_op = t
            break
    assert norm_op is not None
    assert tuple(norm_op.mean) == (0.5, 0.5, 0.5)
    assert tuple(norm_op.std) == (0.5, 0.5, 0.5)


def test_9_supported_image_input_formats(default_agent, synthetic_retinal_image):
    """Test 9: Supported image input formats (PIL, numpy RGB, RGBA, Grayscale) are handled."""
    # 1. PIL Image
    rgb_1, t_1, e_1 = default_agent._preprocess_input(synthetic_retinal_image)
    assert e_1 is None and rgb_1.shape == (224, 224, 3) and t_1.shape == (1, 3, 224, 224)

    # 2. Numpy RGB
    arr_rgb = np.array(synthetic_retinal_image)
    rgb_2, t_2, e_2 = default_agent._preprocess_input(arr_rgb)
    assert e_2 is None and rgb_2.shape == (224, 224, 3) and t_2.shape == (1, 3, 224, 224)

    # 3. Numpy RGBA
    arr_rgba = np.dstack([arr_rgb, np.full((224, 224), 255, dtype=np.uint8)])
    rgb_3, t_3, e_3 = default_agent._preprocess_input(arr_rgba)
    assert e_3 is None and rgb_3.shape == (224, 224, 3) and t_3.shape == (1, 3, 224, 224)

    # 4. Numpy Grayscale
    arr_gray = arr_rgb[:, :, 1]
    rgb_4, t_4, e_4 = default_agent._preprocess_input(arr_gray)
    assert e_4 is None and rgb_4.shape == (224, 224, 3) and t_4.shape == (1, 3, 224, 224)


def test_10_invalid_input_returns_structured_error(
    default_agent, successful_classification_report
):
    """Test 10: Invalid input returns structured error without crashing."""
    rep = default_agent.generate_explanation(
        "nonexistent_image_file.png",
        successful_classification_report,
    )
    assert rep.status == ExplanationStatus.FAILED_EXPLANATION.value
    assert rep.error_message is not None
    assert "Preprocessing failed" in rep.error_message


# =========================================================================
# Category 3: Attention Rollout (Tests 11 - 16)
# =========================================================================

def test_11_existing_attention_rollout_implementation_called(
    default_agent, synthetic_retinal_image, successful_classification_report
):
    """Test 11: Existing AttentionRollout implementation is called."""
    with patch.object(
        default_agent.rollout, "get_attention_maps", wraps=default_agent.rollout.get_attention_maps
    ) as mock_get_attn:
        rep = default_agent.generate_explanation(
            synthetic_retinal_image, successful_classification_report, image_id="test_rollout_called"
        )
        assert rep.status == ExplanationStatus.SUCCESS.value
        assert mock_get_attn.call_count == 1


def test_12_output_attention_map_14x14_resolution(
    default_agent, synthetic_retinal_image
):
    """Test 12: Output attention grid has the expected 14x14 patch resolution before interpolation."""
    _, tensor, _ = default_agent._preprocess_input(synthetic_retinal_image)
    _, attns = default_agent.rollout.get_attention_maps(tensor)
    grid = default_agent.rollout.compute_rollout(attns)
    assert grid.shape == (14, 14)
    assert 0.0 <= grid.min()
    assert grid.max() <= 1.0


def test_13_heatmap_valid_dimensions_and_finite_pixels(
    default_agent, synthetic_retinal_image, successful_classification_report
):
    """Test 13: Heatmap has valid dimensions (224x224x3) and finite pixel values."""
    rep = default_agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report, image_id="test_heat_dims"
    )
    assert rep.status == ExplanationStatus.SUCCESS.value
    heat_path = Path(rep.heatmap_path)
    assert heat_path.exists()
    with Image.open(heat_path) as img:
        assert img.size == (224, 224)
        arr = np.array(img)
        assert arr.shape == (224, 224, 3)
        assert np.isfinite(arr).all()


def test_14_overlay_generated_successfully(
    default_agent, synthetic_retinal_image, successful_classification_report
):
    """Test 14: Overlay is generated successfully with valid shape."""
    rep = default_agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report, image_id="test_over_dims"
    )
    assert rep.status == ExplanationStatus.SUCCESS.value
    over_path = Path(rep.overlay_path)
    assert over_path.exists()
    with Image.open(over_path) as img:
        assert img.size == (224, 224)


def test_15_output_files_exist_and_readable(
    default_agent, synthetic_retinal_image, successful_classification_report
):
    """Test 15: Output files exist and are readable."""
    sample_id = "test_files_readable"
    rep = default_agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report, image_id=sample_id
    )
    assert rep.status == ExplanationStatus.SUCCESS.value
    subfolder = default_agent.output_dir / "individual" / sample_id

    for fname in ["original.png", "attention_map.png", "heatmap.png", "overlay.png"]:
        p = subfolder / fname
        assert p.is_file(), f"Expected file missing: {p}"
        with Image.open(p) as img:
            assert img.size == (224, 224)


def test_16_output_paths_recorded_in_report(
    default_agent, synthetic_retinal_image, successful_classification_report
):
    """Test 16: Output paths are recorded correctly in ExplanationReport."""
    sample_id = "test_paths_recorded"
    rep = default_agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report, image_id=sample_id
    )
    assert rep.status == ExplanationStatus.SUCCESS.value
    assert rep.attention_map_path is not None
    assert rep.heatmap_path is not None
    assert rep.overlay_path is not None
    assert Path(rep.attention_map_path).exists()
    assert Path(rep.heatmap_path).exists()
    assert Path(rep.overlay_path).exists()


# =========================================================================
# Category 4: Failure Handling (Tests 17 - 21)
# =========================================================================

def test_17_missing_checkpoint_returns_structured_failure(
    synthetic_retinal_image, successful_classification_report
):
    """Test 17: Missing checkpoint returns structured failure."""
    agent = ExplainabilityAgent(
        checkpoint_path="nonexistent_checkpoint.pth",
        auto_load=True,
    )
    assert agent.rollout is None
    rep = agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report
    )
    assert rep.status == ExplanationStatus.FAILED_EXPLANATION.value
    assert "not initialized" in rep.error_message


def test_18_attention_rollout_exception_returns_structured_failure(
    synthetic_retinal_image, successful_classification_report
):
    """Test 18: AttentionRollout exception returns structured failure."""
    mock_rollout = MagicMock()
    mock_rollout.get_attention_maps.side_effect = RuntimeError("Simulated attention capture failure")
    agent = ExplainabilityAgent(rollout=mock_rollout, auto_load=False)

    rep = agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report
    )
    assert rep.status == ExplanationStatus.FAILED_EXPLANATION.value
    assert "Attention Rollout calculation failed" in rep.error_message


def test_19_heatmap_generation_failure_returns_structured_failure(
    synthetic_retinal_image, successful_classification_report
):
    """Test 19: Heatmap generation failure returns structured failure."""
    mock_rollout = MagicMock()
    mock_rollout.get_attention_maps.return_value = (torch.randn(1, 5), [torch.randn(1, 3, 197, 197)])
    mock_rollout.compute_rollout.return_value = np.zeros((14, 14))
    mock_rollout.generate_heatmap.side_effect = ValueError("Interpolation error")
    agent = ExplainabilityAgent(rollout=mock_rollout, auto_load=False)

    rep = agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report
    )
    assert rep.status == ExplanationStatus.FAILED_EXPLANATION.value
    assert "Attention Rollout calculation failed" in rep.error_message


def test_20_file_writing_failure_returns_structured_failure(
    synthetic_retinal_image, successful_classification_report, default_agent
):
    """Test 20: File-writing failure returns structured failure."""
    with patch("PIL.Image.Image.save", side_effect=OSError("Disk full or permission denied")):
        rep = default_agent.generate_explanation(
            synthetic_retinal_image, successful_classification_report, image_id="test_io_error"
        )
        assert rep.status == ExplanationStatus.FAILED_EXPLANATION.value
        assert "Artifact persistence failed" in rep.error_message


def test_21_successful_classification_report_preserved_after_xai_failure(
    synthetic_retinal_image, successful_classification_report
):
    """Test 21: Successful ClassificationReport values remain unchanged after XAI failure."""
    mock_rollout = MagicMock()
    mock_rollout.get_attention_maps.side_effect = RuntimeError("Attention failed")
    agent = ExplainabilityAgent(rollout=mock_rollout, auto_load=False)

    rep = agent.generate_explanation(
        synthetic_retinal_image, successful_classification_report
    )
    assert rep.status == ExplanationStatus.FAILED_EXPLANATION.value
    # Crucially verify classification information is preserved
    assert rep.predicted_grade == successful_classification_report.predicted_grade
    assert rep.predicted_grade_label == successful_classification_report.predicted_grade_label
    assert rep.confidence == successful_classification_report.confidence
    # ClassificationReport itself remains untouched
    assert successful_classification_report.status == ClassificationStatus.SUCCESS.value
