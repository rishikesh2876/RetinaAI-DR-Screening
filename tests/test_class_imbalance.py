"""Unit tests for Class Imbalance Datasets, Checkpoints, and Metrics."""

from pathlib import Path
import pandas as pd
import pytest
import torch

from src.models.model_loader import load_checkpoint
from src.utils.constants import NUM_CLASSES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_undersampling_dataset_structure():
    csv_path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "undersampling" / "balanced_train.csv"
    assert csv_path.exists(), "Undersampled dataset CSV does not exist!"
    df = pd.read_csv(csv_path)
    assert len(df) == 963
    counts = df["diagnosis"].value_counts().to_dict()
    assert counts[0] == 207
    assert counts[1] == 207
    assert counts[2] == 207
    assert counts[3] == 135
    assert counts[4] == 207
    assert len(df["id_code"].unique()) == len(df), "Detected duplicates in undersampled set!"


def test_pca_image_counts_and_conservation():
    summary_path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "pca" / "pca_image_count_summary.csv"
    assert summary_path.exists()
    df = pd.read_csv(summary_path)
    assert len(df) == 3
    for _, row in df.iterrows():
        assert row["original_image_count"] == 2562
        assert row["preserved_image_count"] + row["removed_image_count"] == 2562
        assert row["verified_exact_sum"] is True or row["verified_exact_sum"] == "True"


def test_ddpm_balanced_dataset_structure():
    csv_path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "balanced_train.csv"
    assert csv_path.exists(), "DDPM balanced dataset CSV does not exist!"
    df = pd.read_csv(csv_path)
    assert len(df) == 6315
    counts = df["diagnosis"].value_counts().to_dict()
    for c in range(NUM_CLASSES):
        assert counts[c] == 1263, f"Class {c} does not match target count 1263!"
    assert len(df["id_code"].unique()) == len(df)


def test_model_checkpoints_loadable():
    checkpoints = [
        PROJECT_ROOT / "checkpoints" / "class_imbalance" / "undersampling" / "best_model.pth",
        PROJECT_ROOT / "checkpoints" / "class_imbalance" / "pca" / "thresh_0.90" / "best_model.pth",
        PROJECT_ROOT / "checkpoints" / "class_imbalance" / "pca" / "thresh_0.95" / "best_model.pth",
        PROJECT_ROOT / "checkpoints" / "class_imbalance" / "pca" / "thresh_0.98" / "best_model.pth",
        PROJECT_ROOT / "checkpoints" / "class_imbalance" / "gan_diffusion" / "best_model.pth",
    ]
    for ckpt_path in checkpoints:
        assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
        ckpt = load_checkpoint(ckpt_path, device="cpu")
        assert "model_state_dict" in ckpt
        assert "best_val_loss" in ckpt


def test_final_comparison_csv_structure():
    comp_csv = PROJECT_ROOT / "outputs" / "class_imbalance" / "final_comparison" / "model_comparison.csv"
    assert comp_csv.exists()
    df = pd.read_csv(comp_csv)
    assert len(df) == 6
    required_cols = [
        "Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
        "Weighted F1", "QWK", "Grade 0 Recall", "Grade 1 Recall",
        "Grade 2 Recall", "Grade 3 Recall", "Grade 4 Recall",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column {col} in model comparison CSV"
