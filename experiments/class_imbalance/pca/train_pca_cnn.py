"""Train EfficientNet-B0 on the PCA-reduced preserved image datasets (thresholds 0.90, 0.95, 0.98)."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.class_imbalance.cnn_trainer import train_cnn_experiment
from src.utils.logger import get_logger

logger = get_logger("TrainPCACNN")


def train_single_pca_threshold(thresh: float):
    thresh_str = f"{thresh:.2f}"
    train_csv = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "pca" / f"preserved_images_thresh_{thresh_str}.csv"
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "class_imbalance" / "pca" / f"thresh_{thresh_str}" / "best_model.pth"
    output_dir = PROJECT_ROOT / "outputs" / "class_imbalance" / "pca" / f"thresh_{thresh_str}"

    if not train_csv.exists():
        raise FileNotFoundError(f"Preserved images CSV not found: {train_csv}")

    logger.info(f"Starting PCA training for threshold {thresh_str}...")
    metrics = train_cnn_experiment(
        experiment_name=f"PCA_Thresh_{thresh_str}",
        train_df_or_path=train_csv,
        checkpoint_save_path=checkpoint_path,
        output_dir=output_dir,
        batch_size=16,
        stage1_epochs=3,
        stage2_epochs=12,
        early_stopping_patience=5,
    )
    logger.info(f"PCA {thresh_str} Completed: Val Macro F1: {metrics['best_val_macro_f1']}, QWK: {metrics['best_val_qwk']}")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=None, help="Train specific threshold (0.90, 0.95, 0.98) or all if None")
    args = parser.parse_args()

    thresholds = [args.threshold] if args.threshold is not None else [0.90, 0.95, 0.98]
    for th in thresholds:
        train_single_pca_threshold(th)


if __name__ == "__main__":
    main()
