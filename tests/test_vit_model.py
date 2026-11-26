"""Unit tests for Vision Transformer Tiny (ViT-Tiny) architecture."""

import pytest
import torch
import torch.nn as nn

from src.models.vit_model import RetinaViTTiny, build_vit_tiny, VIT_TINY_MODEL_NAME
from src.utils.constants import NUM_CLASSES


def test_vit_tiny_initialization():
    model = build_vit_tiny(num_classes=NUM_CLASSES, pretrained=False)
    assert isinstance(model, RetinaViTTiny)
    assert model.vit.head.out_features == 5
    assert model.vit.head.in_features == 192


def test_vit_tiny_forward_shape():
    model = build_vit_tiny(num_classes=NUM_CLASSES, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 5)
    assert not torch.isnan(logits).any()


def test_vit_tiny_freeze_and_unfreeze():
    model = build_vit_tiny(num_classes=NUM_CLASSES, pretrained=False, freeze_backbone=True)
    counts_frozen = model.count_parameters()
    # When frozen, only head is trainable
    assert counts_frozen["trainable_parameters"] == 192 * 5 + 5  # 965
    assert counts_frozen["frozen_parameters"] > 5_000_000

    # Unfreeze
    model.unfreeze_backbone()
    counts_unfrozen = model.count_parameters()
    assert counts_unfrozen["frozen_parameters"] == 0
    assert counts_unfrozen["trainable_parameters"] == counts_unfrozen["total_parameters"]


def test_vit_tiny_gpu_passes():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    model = build_vit_tiny(num_classes=NUM_CLASSES, pretrained=False).to(device)
    x = torch.randn(4, 3, 224, 224, device=device)
    targets = torch.tensor([0, 1, 2, 3], device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Forward
    out = model(x)
    assert out.shape == (4, 5)

    # Backward
    loss = criterion(out, targets)
    loss.backward()
    optimizer.step()
    assert not torch.isnan(loss)
