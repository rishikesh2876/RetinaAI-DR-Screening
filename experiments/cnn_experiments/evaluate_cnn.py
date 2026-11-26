"""Evaluation script for RetinaAI trained CNN (EfficientNet-B0) on validation data."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.evaluation.confusion_matrix import plot_classwise_metrics, plot_confusion_matrix
from src.evaluation.metrics import compute_classification_metrics, generate_classification_report_df
from src.models.model_loader import load_trained_cnn
from src.models.model_utils import RetinaDataset, get_validation_transforms
from src.utils.constants import DEFAULT_IMAGE_SIZE, DR_CLASS_NAMES
from src.utils.helpers import save_json
from src.utils.logger import get_logger

logger = get_logger("EvaluateCNN")


def evaluate_cnn_checkpoint(
    checkpoint_path: Path = PROJECT_ROOT / "checkpoints/cnn/best_model.pth",
    splits_csv: Path = PROJECT_ROOT / "data/splits/validation.csv",
    images_dir: Path = PROJECT_ROOT / "data/processed/validation",
    outputs_eval_dir: Path = PROJECT_ROOT / "outputs/evaluation",
    batch_size: int = 8,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    """Runs thorough validation evaluation and produces plots and classification metrics."""
    logger.info("=" * 65)
    logger.info(f"Evaluating CNN Checkpoint: {checkpoint_path}")
    logger.info("=" * 65)

    outputs_eval_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    logger.info(f"Inference device: {device}")

    # 1. Load model
    model = load_trained_cnn(checkpoint_path, device=device)

    # 2. Setup DataLoader
    val_transform = get_validation_transforms()
    val_dataset = RetinaDataset(
        df_or_csv=splits_csv,
        img_dir=images_dir,
        transform=val_transform,
        is_raw=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    # 3. Inference
    all_preds = []
    all_targets = []
    all_ids = []

    with torch.no_grad():
        for images, targets, ids in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())
            all_ids.extend(ids)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    # 4. Compute metrics
    metrics = compute_classification_metrics(y_true, y_pred)
    logger.info("Evaluation Results:")
    logger.info(f"  Accuracy                : {metrics['accuracy']:.4f}")
    logger.info(f"  Macro F1-Score          : {metrics['macro_f1']:.4f}")
    logger.info(f"  Quadratic Weighted Kappa: {metrics['quadratic_weighted_kappa']:.4f}")
    logger.info(f"  Macro Precision         : {metrics['macro_precision']:.4f}")
    logger.info(f"  Macro Recall            : {metrics['macro_recall']:.4f}")

    # 5. Save metrics JSON
    metrics_json_path = outputs_eval_dir / "cnn_metrics.json"
    save_json(metrics, metrics_json_path)
    logger.info(f"Saved metrics JSON to {metrics_json_path}")

    # 6. Save Classification Report CSV
    df_report = generate_classification_report_df(y_true, y_pred)
    report_csv_path = outputs_eval_dir / "cnn_classification_report.csv"
    df_report.to_csv(report_csv_path, index=False)
    logger.info(f"Saved classification report CSV to {report_csv_path}")

    # 7. Generate and save Confusion Matrix plot
    cm_path = outputs_eval_dir / "cnn_confusion_matrix.png"
    plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        output_path=cm_path,
        title="RetinaAI EfficientNet-B0 Confusion Matrix (Validation Set)",
    )

    # 8. Generate and save Class-wise Metrics bar chart
    classwise_plot_path = outputs_eval_dir / "cnn_classwise_metrics.png"
    plot_classwise_metrics(
        classwise_dict=metrics["classwise_metrics"],
        output_path=classwise_plot_path,
        title="EfficientNet-B0 Class-wise Performance on Validation Set",
    )

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate RetinaAI CNN Model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/cnn/best_model.pth", help="Path to checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    args = parser.parse_args()

    ckpt_path = PROJECT_ROOT / args.checkpoint
    evaluate_cnn_checkpoint(checkpoint_path=ckpt_path, device_str=args.device)


if __name__ == "__main__":
    main()
