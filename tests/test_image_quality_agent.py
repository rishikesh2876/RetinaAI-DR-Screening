"""Unit tests for ImageQualityAgent in RetinaAI Screening Pipeline.

Tests:
1. Schema integrity and typed dictionary output.
2. The 13 real retinal reference images across varying resolutions (640x480, 819x614, 2048x1536).
3. The 9 synthetic edge cases (black, extreme blur, severe under/overexposure,
   borderline blur, borderline under/overexposure, invalid file, small resolution).
4. Multi-modal input types (Path, str, PIL Image, numpy RGB, RGBA, Grayscale).
5. Strict agent boundary validation (no classification, no diagnosis, no lesion detection).
"""

import tempfile
from pathlib import Path
import pytest
import numpy as np
import cv2
from PIL import Image

from src.agents import ImageQualityAgent
from src.schemas import (
    BlurStatus,
    ExposureStatus,
    OverallQualityStatus,
    QualityReport,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 13 Real Retinal Reference Images from APTOS Dataset
REFERENCE_IMAGES = [
    PROJECT_ROOT / "data" / "raw" / "train_images" / "014508ccb9cb.png",  # #1: 819x614, Borderline Blur
    PROJECT_ROOT / "data" / "raw" / "train_images" / "06024377d573.png",  # #2: 640x480, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "12e6e66c80a7.png",  # #3: 640x480, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "188a9323be03.png",  # #4: 640x480, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "1dbdc32c17db.png",  # #5: 640x480, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "01d9477b1171.png",  # #6: 819x614, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "04aef84a2cc1.png",  # #7: 819x614, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "050bb1eafa76.png",  # #8: 819x614, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "005b95c28852.png",  # #9: 2048x1536, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "0151781fe50b.png",  # #10: 2048x1536, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "022f820027b8.png",  # #11: 2048x1536, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "06586082a24d.png",  # #12: 2048x1536, Sharp
    PROJECT_ROOT / "data" / "raw" / "train_images" / "0709652336e2.png",  # #13: 2048x1536, Sharp
]


@pytest.fixture(scope="module")
def agent() -> ImageQualityAgent:
    return ImageQualityAgent()


@pytest.fixture(scope="module")
def base_fundus_image() -> np.ndarray:
    """Provides a high-quality real fundus image as numpy RGB array for edge-case generation."""
    sample_path = REFERENCE_IMAGES[1]  # 06024377d573.png
    assert sample_path.exists(), f"Reference sample missing: {sample_path}"
    with Image.open(sample_path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


# =========================================================================
# 1. Schema & Data Model Tests
# =========================================================================

def test_quality_report_schema():
    rep = QualityReport(
        image_id="test_img_001",
        blur_variance=45.2,
        blur_status=BlurStatus.SHARP.value,
        mean_retinal_intensity=85.0,
        exposure_status=ExposureStatus.NORMAL_EXPOSURE.value,
        overall_status=OverallQualityStatus.PASS.value,
        continue_automated_grading=True,
        quality_warnings=[],
        rejection_reason=None,
    )
    d = rep.to_dict()
    assert d["image_id"] == "test_img_001"
    assert d["blur_variance"] == 45.2
    assert d["blur_status"] == "SHARP"
    assert d["mean_retinal_intensity"] == 85.0
    assert d["exposure_status"] == "NORMAL_EXPOSURE"
    assert d["overall_status"] == "PASS"
    assert d["continue_automated_grading"] is True
    assert d["quality_warnings"] == []
    assert d["rejection_reason"] is None


# =========================================================================
# 2. 13 Reference Retinal Images Tests
# =========================================================================

def test_all_13_reference_images_exist():
    for p in REFERENCE_IMAGES:
        assert p.exists(), f"Reference image does not exist: {p}"


def test_reference_image_1_borderline_blur(agent):
    """Image 1 (014508ccb9cb.png, 819x614) has borderline blur (5.0 <= var <= 25.0) and normal exposure."""
    p = REFERENCE_IMAGES[0]
    rep = agent.assess_image(p)

    assert rep.image_id == "014508ccb9cb"
    assert 5.0 <= rep.blur_variance <= 25.0
    assert rep.blur_status == BlurStatus.BORDERLINE_BLUR.value
    assert 35.0 <= rep.mean_retinal_intensity <= 215.0
    assert rep.exposure_status == ExposureStatus.NORMAL_EXPOSURE.value
    assert rep.overall_status == OverallQualityStatus.BORDERLINE.value
    assert rep.continue_automated_grading is True
    assert len(rep.quality_warnings) > 0
    assert rep.rejection_reason is None


@pytest.mark.parametrize("idx", range(1, 13))
def test_reference_images_2_to_13_sharp_and_pass(agent, idx):
    """Images 2 to 13 are sharp (var > 25.0), normal exposure, and cleanly pass."""
    p = REFERENCE_IMAGES[idx]
    rep = agent.assess_image(p)

    assert rep.blur_variance > 25.0
    assert rep.blur_status == BlurStatus.SHARP.value
    assert 35.0 <= rep.mean_retinal_intensity <= 215.0
    assert rep.exposure_status == ExposureStatus.NORMAL_EXPOSURE.value
    assert rep.overall_status == OverallQualityStatus.PASS.value
    assert rep.continue_automated_grading is True
    assert rep.quality_warnings == []
    assert rep.rejection_reason is None


def test_all_13_continue_grading(agent):
    """All 13 reference images must permit automated grading to proceed."""
    for p in REFERENCE_IMAGES:
        rep = agent.assess_image(p)
        assert rep.continue_automated_grading is True, f"Image {p.name} unexpectedly rejected"


# =========================================================================
# 3. The 9 Synthetic Edge Cases
# =========================================================================

def test_edge_case_1_completely_black(agent):
    """Edge 1: Completely black image (0 intensity) -> REJECT."""
    black_img = np.zeros((300, 300, 3), dtype=np.uint8)
    rep = agent.assess_image(black_img, image_id="edge_1_black")

    assert rep.overall_status == OverallQualityStatus.REJECT.value
    assert rep.continue_automated_grading is False
    assert rep.exposure_status == ExposureStatus.SEVERELY_UNDEREXPOSED.value
    assert rep.blur_status == BlurStatus.EXCESSIVE_BLUR.value
    assert rep.rejection_reason is not None


def test_edge_case_2_extremely_blurred(agent, base_fundus_image):
    """Edge 2: Extremely blurred image (Gaussian blur sigma=25) -> REJECT (Excessive Blur)."""
    blurred = cv2.GaussianBlur(base_fundus_image, (51, 51), 25.0)
    rep = agent.assess_image(blurred, image_id="edge_2_extreme_blur")

    assert rep.blur_variance < 5.0
    assert rep.blur_status == BlurStatus.EXCESSIVE_BLUR.value
    assert rep.overall_status == OverallQualityStatus.REJECT.value
    assert rep.continue_automated_grading is False
    assert "Excessive blur" in rep.rejection_reason


def test_edge_case_3_severely_underexposed(agent, base_fundus_image):
    """Edge 3: Severely underexposed image (mean retinal intensity < 25.0) -> REJECT."""
    gray = cv2.cvtColor(base_fundus_image, cv2.COLOR_RGB2GRAY)
    mask = gray > 10
    underexposed = base_fundus_image.astype(np.float32)
    # Scale retinal pixels to mean ~ 15
    retinal_pixels = underexposed[mask]
    underexposed[mask] = retinal_pixels * (15.0 / retinal_pixels.mean())
    underexposed = np.clip(underexposed, 0, 255).astype(np.uint8)

    rep = agent.assess_image(underexposed, image_id="edge_3_severe_under")

    assert rep.mean_retinal_intensity < 25.0
    assert rep.exposure_status == ExposureStatus.SEVERELY_UNDEREXPOSED.value
    assert rep.overall_status == OverallQualityStatus.REJECT.value
    assert rep.continue_automated_grading is False
    assert "Severe underexposure" in rep.rejection_reason


def test_edge_case_4_severely_overexposed(agent, base_fundus_image):
    """Edge 4: Severely overexposed image (mean retinal intensity > 230.0) -> REJECT."""
    gray = cv2.cvtColor(base_fundus_image, cv2.COLOR_RGB2GRAY)
    mask = gray > 10
    overexposed = base_fundus_image.astype(np.float32)
    retinal_pixels = overexposed[mask]
    overexposed[mask] = np.clip(retinal_pixels + (240.0 - retinal_pixels.mean()), 0, 255)
    overexposed = np.clip(overexposed, 0, 255).astype(np.uint8)

    rep = agent.assess_image(overexposed, image_id="edge_4_severe_over")

    assert rep.mean_retinal_intensity > 230.0
    assert rep.exposure_status == ExposureStatus.SEVERELY_OVEREXPOSED.value
    assert rep.overall_status == OverallQualityStatus.REJECT.value
    assert rep.continue_automated_grading is False
    assert "Severe overexposure" in rep.rejection_reason


def test_edge_case_5_borderline_blur(agent):
    """Edge 5: Borderline blurred fundus (5.0 <= var <= 25.0) -> BORDERLINE, continue=True."""
    # Using 01d9477b1171 with tuned Gaussian blur (k=7, sigma=1.5)
    p = PROJECT_ROOT / "data" / "raw" / "train_images" / "01d9477b1171.png"
    img = Image.open(p).convert("RGB")
    arr = np.array(img)
    blurred = cv2.GaussianBlur(arr, (7, 7), 1.5)

    rep = agent.assess_image(blurred, image_id="edge_5_borderline_blur")

    assert 5.0 <= rep.blur_variance <= 25.0
    assert rep.blur_status == BlurStatus.BORDERLINE_BLUR.value
    assert rep.overall_status == OverallQualityStatus.BORDERLINE.value
    assert rep.continue_automated_grading is True
    assert len(rep.quality_warnings) > 0
    assert rep.rejection_reason is None


def test_edge_case_6_borderline_underexposed(agent):
    """Edge 6: Borderline underexposed (25.0 <= mean < 35.0, sharp) -> BORDERLINE, continue=True."""
    p = PROJECT_ROOT / "data" / "raw" / "train_images" / "022f820027b8.png"
    img = Image.open(p).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    mask = gray > 10
    current_m = gray[mask].mean()
    arr[mask] = np.clip(arr[mask] - (current_m - 15.0), 11, 255)
    borderline_under = arr.astype(np.uint8)

    rep = agent.assess_image(borderline_under, image_id="edge_6_borderline_under")

    assert 25.0 <= rep.mean_retinal_intensity < 35.0
    assert rep.exposure_status == ExposureStatus.BORDERLINE_UNDEREXPOSED.value
    assert rep.overall_status == OverallQualityStatus.BORDERLINE.value
    assert rep.continue_automated_grading is True
    assert len(rep.quality_warnings) > 0
    assert rep.rejection_reason is None


def test_edge_case_7_borderline_overexposed(agent):
    """Edge 7: Borderline overexposed (215.0 < mean <= 230.0, sharp) -> BORDERLINE, continue=True."""
    p = PROJECT_ROOT / "data" / "raw" / "train_images" / "022f820027b8.png"
    img = Image.open(p).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    mask = gray > 10
    arr[mask] = np.clip(arr[mask] + 120.0, 0, 255)
    borderline_over = arr.astype(np.uint8)

    rep = agent.assess_image(borderline_over, image_id="edge_7_borderline_over")

    assert 215.0 < rep.mean_retinal_intensity <= 230.0
    assert rep.exposure_status == ExposureStatus.BORDERLINE_OVEREXPOSED.value
    assert rep.overall_status == OverallQualityStatus.BORDERLINE.value
    assert rep.continue_automated_grading is True
    assert len(rep.quality_warnings) > 0
    assert rep.rejection_reason is None


def test_edge_case_8_invalid_non_image_file(agent):
    """Edge 8: Invalid non-image file -> INVALID_INPUT, continue=False."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("This is a plain text file, not an ophthalmic retinal image.")
        tmp_path = f.name

    try:
        rep = agent.assess_image(tmp_path, image_id="edge_8_non_image")
        assert rep.overall_status == OverallQualityStatus.INVALID_INPUT.value
        assert rep.continue_automated_grading is False
        assert rep.blur_variance is None
        assert rep.mean_retinal_intensity is None
        assert rep.rejection_reason is not None
        assert "Invalid image input" in rep.rejection_reason
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def test_edge_case_9_small_resolution(agent):
    """Edge 9: Image smaller than minimum required 224x224 (e.g. 100x100) -> INVALID_INPUT."""
    small_img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    rep = agent.assess_image(small_img, image_id="edge_9_small")

    assert rep.overall_status == OverallQualityStatus.INVALID_INPUT.value
    assert rep.continue_automated_grading is False
    assert rep.blur_variance is None
    assert rep.mean_retinal_intensity is None
    assert "below the minimum required resolution" in rep.rejection_reason


# =========================================================================
# 4. Multi-modal Input Format Tests
# =========================================================================

def test_input_formats(agent, base_fundus_image):
    # 1. str path
    rep_str = agent.assess_image(str(REFERENCE_IMAGES[1]))
    assert rep_str.continue_automated_grading is True

    # 2. Path object
    rep_path = agent.assess_image(REFERENCE_IMAGES[1])
    assert rep_path.continue_automated_grading is True

    # 3. PIL Image
    pil_img = Image.fromarray(base_fundus_image)
    rep_pil = agent.assess_image(pil_img)
    assert rep_pil.continue_automated_grading is True

    # 4. Numpy RGBA
    rgba_img = np.dstack([base_fundus_image, np.ones(base_fundus_image.shape[:2], dtype=np.uint8) * 255])
    rep_rgba = agent.assess_image(rgba_img)
    assert rep_rgba.continue_automated_grading is True

    # 5. Numpy Grayscale
    gray_img = cv2.cvtColor(base_fundus_image, cv2.COLOR_RGB2GRAY)
    rep_gray = agent.assess_image(gray_img)
    assert rep_gray.continue_automated_grading is True


# =========================================================================
# 5. Strict Scope Boundary Tests
# =========================================================================

def test_agent_scope_boundaries(agent):
    """Agent must NOT have diagnostic or lesion classification capabilities."""
    forbidden_methods = [
        "predict_dr_grade",
        "classify_retinopathy",
        "detect_microaneurysms",
        "detect_hemorrhages",
        "detect_exudates",
        "generate_attention_map",
        "diagnose",
    ]
    for method in forbidden_methods:
        assert not hasattr(agent, method), f"ImageQualityAgent illegally contains '{method}'"
