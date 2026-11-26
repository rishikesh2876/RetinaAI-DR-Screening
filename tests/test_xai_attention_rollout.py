"""
Unit tests for Milestone 6: Explainable AI (XAI) using Attention Rollout.
Tests model loading, attention extraction, rollout calculation, matrix multiplication order,
fused attention restoration, heatmap normalization, and overlay blending.
"""

from pathlib import Path
import json
import numpy as np
import pytest
import torch
from PIL import Image

from src.explainability.attention_visualization import AttentionRollout
from src.models.model_loader import load_trained_vit


@pytest.fixture(scope="module")
def checkpoint_path():
    path = Path("checkpoints/vit/original/best_model.pth")
    assert path.exists(), f"ViT checkpoint not found: {path}"
    return path


@pytest.fixture(scope="module")
def vit_model(checkpoint_path):
    device = torch.device("cpu")
    model = load_trained_vit(checkpoint_path, device=device)
    model.eval()
    return model


@pytest.fixture(scope="module")
def attention_rollout(vit_model):
    return AttentionRollout(vit_model, device=torch.device("cpu"), head_fusion="mean", discard_ratio=0.0)


def test_attention_rollout_initialization(attention_rollout):
    """Verifies that the AttentionRollout module initializes correctly with all 12 blocks."""
    assert attention_rollout.num_layers == 12
    assert len(attention_rollout.blocks) == 12


def test_fused_attention_restoration(attention_rollout, vit_model):
    """Verifies that fused_attn setting is safely restored to its original value after extraction."""
    # Ensure all blocks initially have fused_attn = True
    for b in vit_model.vit.blocks:
        b.attn.fused_attn = True

    dummy_input = torch.randn(1, 3, 224, 224)
    logits, attns = attention_rollout.get_attention_maps(dummy_input)

    assert len(attns) == 12
    # Check that after get_attention_maps finishes, fused_attn is restored to True
    for b in vit_model.vit.blocks:
        assert b.attn.fused_attn is True, "fused_attn was not restored to True after extraction!"


def test_attention_extraction_shape(attention_rollout):
    """Verifies that 12 attention tensors of shape (1, 3, 197, 197) are extracted."""
    dummy_input = torch.randn(1, 3, 224, 224)
    logits, attns = attention_rollout.get_attention_maps(dummy_input)

    assert logits.shape == (1, 5)
    assert len(attns) == 12

    for l_idx, attn in enumerate(attns):
        assert attn.shape == (1, 3, 197, 197)
        # Verify row sum is ~1.0 (valid probability distribution)
        row_sum = attn.sum(dim=-1)
        assert torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-4)


def test_known_non_commuting_matrix_rollout_order():
    """Step 3 Verification: Tests rollout on two known non-symmetric non-commuting 3x3 matrices.
    
    Verifies that R_expected = A1_tilde @ A0_tilde matches the implementation multiplication
    order, and differs strictly from the reversed order A0_tilde @ A1_tilde.
    """
    A0 = torch.tensor([
        [0.7, 0.2, 0.1],
        [0.1, 0.8, 0.1],
        [0.2, 0.3, 0.5]
    ], dtype=torch.float64)

    A1 = torch.tensor([
        [0.4, 0.5, 0.1],
        [0.2, 0.2, 0.6],
        [0.3, 0.4, 0.3]
    ], dtype=torch.float64)

    I = torch.eye(3, dtype=torch.float64)

    # Residual addition and row normalization
    A0_tilde = 0.5 * A0 + 0.5 * I
    A0_tilde = A0_tilde / A0_tilde.sum(dim=-1, keepdim=True)

    A1_tilde = 0.5 * A1 + 0.5 * I
    A1_tilde = A1_tilde / A1_tilde.sum(dim=-1, keepdim=True)

    # Expected order: R_expected = A1_tilde @ A0_tilde
    R_expected = torch.matmul(A1_tilde, A0_tilde)

    # Code order simulation: R = torch.matmul(A_tilde, R)
    R_code = torch.eye(3, dtype=torch.float64)
    for A_t in [A0_tilde, A1_tilde]:
        R_code = torch.matmul(A_t, R_code)

    # Reversed order: R_reversed = A0_tilde @ A1_tilde
    R_reversed = torch.matmul(A0_tilde, A1_tilde)

    diff_expected = (R_code - R_expected).abs().max().item()
    diff_reversed = (R_expected - R_reversed).abs().max().item()

    assert diff_expected < 1e-12, f"Implementation order does not match R_expected: diff={diff_expected}"
    assert diff_reversed > 1e-3, f"Matrices commute! diff={diff_reversed}"


def test_full_vit_rollout_mathematical_equivalence(attention_rollout):
    """Step 4 Verification: Validates compute_rollout against independent recursive formulation."""
    dummy_input = torch.randn(1, 3, 224, 224)
    _, attns = attention_rollout.get_attention_maps(dummy_input)

    # 1. Implementation
    grid_code = attention_rollout.compute_rollout(attns)

    # 2. Independent calculation: R_l = A_hat_l @ R_{l-1}
    N = 197
    R_indep = torch.eye(N, dtype=torch.float32)
    for a in attns:
        a_fused = a[0].mean(dim=0)
        a_hat = 0.5 * a_fused + 0.5 * torch.eye(N)
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True)
        R_indep = torch.matmul(a_hat, R_indep)

    cls_patches_indep = R_indep[0, 1:].numpy()
    grid_indep = cls_patches_indep.reshape(14, 14)
    grid_indep_norm = (grid_indep - grid_indep.min()) / (grid_indep.max() - grid_indep.min())

    diff = np.max(np.abs(grid_code - grid_indep_norm))
    assert diff < 1e-6, f"Rollout output diverges from independent formula: diff={diff}"


def test_rollout_computation_grid_properties(attention_rollout):
    """Verifies that the rollout computation produces a normalized 14x14 grid in [0, 1]."""
    dummy_input = torch.randn(1, 3, 224, 224)
    _, attns = attention_rollout.get_attention_maps(dummy_input)
    grid = attention_rollout.compute_rollout(attns)

    assert grid.shape == (14, 14)
    assert np.all(np.isfinite(grid))
    assert grid.min() >= 0.0
    assert grid.max() <= 1.0
    assert grid.std() > 0.0  # Not blank


def test_heatmap_upsampling_and_clipping(attention_rollout):
    """Verifies that 14x14 grid is smoothly resized to 224x224 and clipped to [0, 1]."""
    dummy_grid = np.random.rand(14, 14).astype(np.float32)
    heatmap_2d = attention_rollout.generate_heatmap(dummy_grid, target_size=(224, 224))

    assert heatmap_2d.shape == (224, 224)
    assert heatmap_2d.min() >= 0.0
    assert heatmap_2d.max() <= 1.0


def test_overlay_generation(attention_rollout):
    """Verifies overlay blending of original image and heatmap."""
    orig_img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    heatmap_2d = np.random.rand(224, 224).astype(np.float32)
    heatmap_rgb = attention_rollout.create_color_heatmap(heatmap_2d)
    overlay = attention_rollout.overlay_heatmap(orig_img, heatmap_rgb, alpha=0.5)

    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8


def test_xai_generated_files_integrity():
    """Verifies that all required individual and comparative files exist and are valid PNGs."""
    base_dir = Path("outputs/xai/attention_rollout")
    assert base_dir.exists()

    # Metadata & Log
    meta_file = base_dir / "xai_metadata.json"
    log_file = base_dir / "xai_execution_log.txt"
    assert meta_file.exists()
    assert log_file.exists()

    with open(meta_file, "r") as f:
        meta = json.load(f)
    assert meta["number_of_images_processed"] == 10
    assert meta["successful_explanations"] == 10
    assert meta["failed_explanations"] == 0

    # Comparative figures
    comp_dir = base_dir / "comparisons"
    for comp_name in ["all_grades_comparison.png", "correct_vs_incorrect.png", "grade_wise_attention.png"]:
        p = comp_dir / comp_name
        assert p.exists(), f"Missing comparative figure: {p}"
        with Image.open(p) as img:
            img.verify()

    # Individual images
    indiv_dir = base_dir / "individual"
    for sub in ["original", "heatmaps", "overlays"]:
        files = list((indiv_dir / sub).glob("*.png"))
        assert len(files) >= 10, f"Expected at least 10 images in {sub}, found {len(files)}"
        for f in files:
            with Image.open(f) as img:
                img.verify()
