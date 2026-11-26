"""Standardized Training Engine for RetinaAI Vision Transformer Tiny (ViT-Tiny) Experiments.

Supports 4 experimental training conditions:
1. Original Dataset (N=2,562)
2. PCA-Reduced Dataset (N=2,516)
3. Random Undersampled Dataset (N=963)
4. DDPM-Balanced Dataset (N=6,315)

Follows a rigorous 2-stage transfer learning schedule:
- Stage 1: Frozen backbone warm-up (classification head only)
- Stage 2: Full backbone fine-tuning with differential learning rates, AdamW, AMP,
  and early stopping, evaluating on the untouched validation set (N=550).
"""

from pathlib import Path
import sys
import time
import json
import argparse
from typing import Any, Dict, List, Optional, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.metrics import compute_classification_metrics
from src.models.vit_model import build_vit_tiny, VIT_TINY_MODEL_NAME
from src.models.model_loader import create_checkpoint_payload, save_checkpoint
from src.models.model_utils import (
    RetinaDataset,
    get_vit_train_augmentation_transforms,
    get_vit_validation_transforms,
)
from src.utils.constants import DEFAULT_IMAGE_SIZE, DEFAULT_RANDOM_SEED, DR_CLASS_NAMES, NUM_CLASSES
from src.utils.helpers import set_seed
from src.utils.logger import get_logger

logger = get_logger("TrainViT")


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float, float]:
    model.train()
    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad()

        if use_amp and device.type == "cuda":
            with autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    metrics = compute_classification_metrics(all_targets, all_preds)
    return epoch_loss, metrics["accuracy"], metrics["macro_f1"]


def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float, float, float, Dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if use_amp and device.type == "cuda":
                with autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, targets)
            else:
                outputs = model(images)
                loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

    val_loss = running_loss / len(loader.dataset)
    metrics = compute_classification_metrics(all_targets, all_preds)
    return (
        val_loss,
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics["quadratic_weighted_kappa"],
        metrics,
        np.array(all_targets),
        np.array(all_preds),
    )


def train_vit_experiment(
    experiment_name: str,
    train_df_or_path: Union[pd.DataFrame, Path, str],
    checkpoint_save_path: Path,
    output_dir: Path,
    train_img_dir: Path = PROJECT_ROOT / "data" / "processed" / "train",
    val_csv_path: Path = PROJECT_ROOT / "data" / "splits" / "validation.csv",
    val_img_dir: Path = PROJECT_ROOT / "data" / "processed" / "validation",
    batch_size: int = 16,
    num_workers: int = 2,
    stage1_epochs: int = 3,
    stage2_epochs: int = 12,
    lr_stage1: float = 5e-4,
    lr_stage2_backbone: float = 3e-5,
    lr_stage2_head: float = 2e-4,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    set_seed(random_seed)
    checkpoint_save_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"=== Starting ViT-Tiny Training: {experiment_name} on {device} ===")

    train_dataset = RetinaDataset(
        df_or_csv=train_df_or_path,
        img_dir=train_img_dir,
        transform=get_vit_train_augmentation_transforms(),
    )
    val_dataset = RetinaDataset(
        df_or_csv=val_csv_path,
        img_dir=val_img_dir,
        transform=get_vit_validation_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Initialize ViT-Tiny with frozen backbone for Stage 1 warm-up
    model = build_vit_tiny(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()
    use_amp = (device.type == "cuda")
    scaler = GradScaler("cuda", enabled=use_amp)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_stage1,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )

    total_epochs = stage1_epochs + stage2_epochs
    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_val_f1 = 0.0
    best_val_qwk = 0.0
    best_val_metrics: Dict[str, Any] = {}
    best_y_true: Optional[np.ndarray] = None
    best_y_pred: Optional[np.ndarray] = None
    patience_counter = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)
    start_time = time.time()

    for epoch in range(1, total_epochs + 1):
        epoch_start = time.time()

        # Stage 2 Unfreezing
        if epoch == stage1_epochs + 1:
            logger.info("Unfreezing ViT-Tiny backbone for Stage 2 fine-tuning...")
            model.unfreeze_backbone()
            # Separate head vs backbone parameter groups
            backbone_params = [p for n, p in model.vit.named_parameters() if "head" not in n]
            head_params = [p for n, p in model.vit.named_parameters() if "head" in n]

            optimizer = torch.optim.AdamW([
                {"params": backbone_params, "lr": lr_stage2_backbone},
                {"params": head_params, "lr": lr_stage2_head},
            ], weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
            )

        train_loss, train_acc, train_f1 = train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )

        val_loss, val_acc, val_f1, val_qwk, val_metrics_dict, y_true_val, y_pred_val = validate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )

        scheduler.step(val_loss)
        epoch_sec = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            f"[{experiment_name}] Epoch [{epoch:02d}/{total_epochs:02d}] ({epoch_sec:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} QWK: {val_qwk:.4f}"
        )

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "train_macro_f1": round(train_f1, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "val_qwk": round(val_qwk, 4),
            "lr": current_lr,
            "duration_s": round(epoch_sec, 2),
        }
        history.append(record)

        if val_loss < best_val_loss or (val_loss <= best_val_loss * 1.05 and val_f1 > best_val_f1):
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_val_qwk = val_qwk
            best_val_metrics = val_metrics_dict
            best_y_true = y_true_val
            best_y_pred = y_pred_val
            patience_counter = 0

            payload = create_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                val_metric=val_f1,
                metric_name="macro_f1",
                model_name=VIT_TINY_MODEL_NAME,
                training_config={
                    "batch_size": batch_size,
                    "stage1_epochs": stage1_epochs,
                    "stage2_epochs": stage2_epochs,
                    "random_seed": random_seed,
                },
            )
            save_checkpoint(payload, checkpoint_save_path)
            logger.info(f"Saved new best checkpoint to {checkpoint_save_path.name} (Val Loss: {val_loss:.4f}, Macro F1: {val_f1:.4f}, QWK: {val_qwk:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience and epoch > stage1_epochs:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break

    total_training_sec = time.time() - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2) if device.type == "cuda" else 0.0
    logger.info(f"Training completed in {total_training_sec:.1f}s | Peak VRAM: {peak_vram_mb:.1f} MB")

    # Save history CSV
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

    # Save metrics JSON
    summary = {
        "experiment_name": experiment_name,
        "architecture": VIT_TINY_MODEL_NAME,
        "training_duration_seconds": round(total_training_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "best_epoch_metrics": best_val_metrics,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_macro_f1": round(best_val_f1, 4),
        "best_val_qwk": round(best_val_qwk, 4),
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Plot loss curve
    epochs_list = [h["epoch"] for h in history]
    plt.figure(figsize=(7, 4), dpi=200)
    plt.plot(epochs_list, [h["train_loss"] for h in history], label="Train Loss", marker="o", color="#1f77b4")
    plt.plot(epochs_list, [h["val_loss"] for h in history], label="Val Loss", marker="s", color="#ff7f0e")
    plt.title(f"Loss Curves – ViT-Tiny ({experiment_name})", fontsize=11, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    # Plot accuracy and F1 curve
    plt.figure(figsize=(7, 4), dpi=200)
    plt.plot(epochs_list, [h["val_acc"] for h in history], label="Val Accuracy", marker="o", color="#2ca02c")
    plt.plot(epochs_list, [h["val_macro_f1"] for h in history], label="Val Macro F1", marker="^", color="#d62728")
    plt.plot(epochs_list, [h["val_qwk"] for h in history], label="Val QWK", marker="d", color="#9467bd")
    plt.title(f"Validation Metrics vs Epochs – ViT-Tiny ({experiment_name})", fontsize=11, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "acc_f1_curve.png")
    plt.close()

    # Confusion matrix
    if best_y_true is not None and best_y_pred is not None:
        plot_confusion_matrix(
            y_true=best_y_true,
            y_pred=best_y_pred,
            class_names=DR_CLASS_NAMES,
            output_path=output_dir / "confusion_matrix.png",
            title=f"Validation Confusion Matrix – ViT-Tiny ({experiment_name})",
            normalize=True,
        )

    return summary


def run_experiment(exp_name: str):
    experiments = {
        "original": {
            "name": "ViT_Tiny_Original",
            "csv": PROJECT_ROOT / "data" / "splits" / "train.csv",
            "ckpt": PROJECT_ROOT / "checkpoints" / "vit" / "original" / "best_model.pth",
            "out": PROJECT_ROOT / "outputs" / "vit" / "original",
        },
        "pca": {
            "name": "ViT_Tiny_PCA_Reduced",
            "csv": PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "pca" / "preserved_images_thresh_0.95.csv",
            "ckpt": PROJECT_ROOT / "checkpoints" / "vit" / "pca" / "best_model.pth",
            "out": PROJECT_ROOT / "outputs" / "vit" / "pca",
        },
        "undersampling": {
            "name": "ViT_Tiny_Random_Undersampling",
            "csv": PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "undersampling" / "balanced_train.csv",
            "ckpt": PROJECT_ROOT / "checkpoints" / "vit" / "undersampling" / "best_model.pth",
            "out": PROJECT_ROOT / "outputs" / "vit" / "undersampling",
        },
        "gan_diffusion": {
            "name": "ViT_Tiny_DDPM_Balanced",
            "csv": PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "balanced_train.csv",
            "ckpt": PROJECT_ROOT / "checkpoints" / "vit" / "gan_diffusion" / "best_model.pth",
            "out": PROJECT_ROOT / "outputs" / "vit" / "gan_diffusion",
        },
    }

    if exp_name not in experiments:
        raise ValueError(f"Unknown experiment: {exp_name}. Choose from {list(experiments.keys())}")

    cfg = experiments[exp_name]
    logger.info(f"Launching ViT-Tiny Experiment: {cfg['name']}")
    return train_vit_experiment(
        experiment_name=cfg["name"],
        train_df_or_path=cfg["csv"],
        checkpoint_save_path=cfg["ckpt"],
        output_dir=cfg["out"],
        batch_size=16,
        stage1_epochs=3,
        stage2_epochs=12,
        early_stopping_patience=5,
    )


def main():
    parser = argparse.ArgumentParser(description="Train ViT-Tiny on DR dataset variants.")
    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=["original", "pca", "undersampling", "gan_diffusion", "all"],
        help="Experiment to train",
    )
    args = parser.parse_args()

    if args.experiment == "all":
        for exp in ["original", "pca", "undersampling", "gan_diffusion"]:
            run_experiment(exp)
    else:
        run_experiment(args.experiment)


if __name__ == "__main__":
    main()
