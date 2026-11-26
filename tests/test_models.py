"""Unit tests for CNN model architecture, DataLoader, checkpoints, and evaluation metrics."""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import torch.nn as nn

from src.evaluation.metrics import compute_classification_metrics
from src.models.cnn_model import RetinaEfficientNetB0, build_efficientnet_b0
from src.models.model_loader import (
    create_checkpoint_payload,
    load_checkpoint,
    save_checkpoint,
)
from src.models.model_utils import (
    RetinaDataset,
    compute_balanced_class_weights,
    get_train_augmentation_transforms,
    get_validation_transforms,
)
from src.utils.constants import NUM_CLASSES


def test_efficientnet_b0_initialization():
    model = build_efficientnet_b0(num_classes=NUM_CLASSES, pretrained=False)
    assert isinstance(model, RetinaEfficientNetB0)
    # Check output layer features
    linear_layer = model.backbone.classifier[1]
    assert linear_layer.out_features == 5
    assert linear_layer.in_features == 1280


def test_efficientnet_b0_forward_shape():
    model = build_efficientnet_b0(num_classes=NUM_CLASSES, pretrained=False)
    model.eval()
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(dummy_input)
    assert logits.shape == (2, 5)
    assert not torch.isnan(logits).any()


def test_backbone_freeze_and_unfreeze():
    model = build_efficientnet_b0(num_classes=NUM_CLASSES, pretrained=False, freeze_backbone=True)
    # Verify backbone features are frozen
    for p in model.backbone.features.parameters():
        assert not p.requires_grad
    # Classifier must remain trainable
    for p in model.backbone.classifier.parameters():
        assert p.requires_grad

    # Test unfreezing
    model.unfreeze_backbone()
    for p in model.parameters():
        assert p.requires_grad


def test_retina_dataset_mapping(tmp_path: Path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for i in range(3):
        Image.new("RGB", (224, 224), color="blue").save(img_dir / f"img_{i}.png")

    df = pd.DataFrame({
        "id_code": ["img_0", "img_1", "img_2"],
        "diagnosis": [0, 2, 4],
    })

    dataset = RetinaDataset(df_or_csv=df, img_dir=img_dir, transform=get_validation_transforms())
    assert len(dataset) == 3

    tensor, label, img_id = dataset[1]
    assert tensor.shape == (3, 224, 224)
    assert label == 2
    assert img_id == "img_1"


def test_balanced_class_weights(tmp_path: Path):
    csv_path = tmp_path / "train.csv"
    # Create imbalanced sample
    df = pd.DataFrame({
        "id_code": [f"id_{i}" for i in range(10)],
        "diagnosis": [0, 0, 0, 0, 0, 1, 1, 2, 3, 4],
    })
    df.to_csv(csv_path, index=False)

    weights = compute_balanced_class_weights(csv_path, num_classes=5)
    assert isinstance(weights, torch.Tensor)
    assert len(weights) == 5
    assert (weights > 0).all()
    # Class 0 (majority) should have lower weight than Class 4 (minority)
    assert weights[0] < weights[4]


def test_loss_calculation():
    criterion = nn.CrossEntropyLoss()
    logits = torch.randn(4, 5)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    loss = criterion(logits, targets)
    assert loss.dim() == 0
    assert not torch.isnan(loss)
    assert loss.item() > 0.0


def test_checkpoint_saving_and_loading(tmp_path: Path):
    ckpt_path = tmp_path / "test_model.pth"
    model = build_efficientnet_b0(num_classes=5, pretrained=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    payload = create_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        epoch=5,
        val_loss=0.45,
        val_metric=0.82,
        metric_name="macro_f1",
    )
    save_checkpoint(payload, ckpt_path)
    assert ckpt_path.is_file()

    model_new = build_efficientnet_b0(num_classes=5, pretrained=False)
    loaded = load_checkpoint(ckpt_path, model=model_new)
    assert loaded["epoch"] == 5
    assert loaded["best_val_loss"] == 0.45
    assert loaded["best_val_metric"] == 0.82


def test_evaluation_metrics_computation():
    y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    y_pred = [0, 1, 2, 3, 4, 0, 1, 2, 4, 3]  # 2 small mistakes
    metrics = compute_classification_metrics(y_true, y_pred)

    assert "accuracy" in metrics
    assert "quadratic_weighted_kappa" in metrics
    assert "macro_f1" in metrics
    assert metrics["accuracy"] == 0.8
    assert metrics["quadratic_weighted_kappa"] > 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_forward_execution():
    device = torch.device("cuda:0")
    model = build_efficientnet_b0(num_classes=5, pretrained=False).to(device)
    model.eval()
    x = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        out = model(x)
    assert out.device.type == "cuda"
    assert out.shape == (2, 5)
