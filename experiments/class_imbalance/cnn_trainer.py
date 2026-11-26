"""Standardized CNN Training Engine for RetinaAI Class Imbalance Experiments.

Trains EfficientNet-B0 on specified training splits while validating strictly on the
untouched validation split (data/splits/validation.csv, N=550).
Supports AMP, two-stage transfer learning, metric logging, checkpointing, and visualization.
"""

from pathlib import Path
import sys
import time
import json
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
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms as T

from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.metrics import compute_classification_metrics
from src.models.cnn_model import build_efficientnet_b0
from src.models.model_loader import create_checkpoint_payload, save_checkpoint
from src.models.model_utils import (
    RetinaDataset,
    get_train_augmentation_transforms,
    get_validation_transforms,
)
from src.utils.constants import DEFAULT_IMAGE_SIZE, DEFAULT_RANDOM_SEED, DR_CLASS_NAMES, NUM_CLASSES
from src.utils.helpers import set_seed
from src.utils.logger import get_logger

logger = get_logger("ClassImbalanceTrainer")


class FlexibleRetinaDataset(Dataset):
    """Retina dataset that can resolve images either from a single folder or individual paths."""

    def __init__(
        self,
        df: pd.DataFrame,
        primary_img_dir: Path,
        fallback_dirs: Optional[List[Path]] = None,
        transform: Optional[T.Compose] = None,
    ):
        self.df = df.copy().reset_index(drop=True)
        self.primary_dir = Path(primary_img_dir)
        self.fallback_dirs = [Path(d) for d in (fallback_dirs or [])]
        self.transform = transform
        self.records = []

        for _, row in self.df.iterrows():
            img_id = str(row["id_code"])
            label = int(row["diagnosis"])
            
            # Check if image_path is directly provided in row
            if "image_path" in row and pd.notna(row["image_path"]):
                p = Path(row["image_path"])
                if p.is_file():
                    self.records.append((img_id, p, label))
                    continue

            # Otherwise resolve by filename in primary and fallback dirs
            found = False
            for cand_dir in [self.primary_dir] + self.fallback_dirs:
                cand_path = cand_dir / f"{img_id}.png"
                if cand_path.is_file():
                    self.records.append((img_id, cand_path, label))
                    found = True
                    break
            
            if not found:
                logger.warning(f"Image not found: {img_id}")

        logger.info(f"FlexibleRetinaDataset initialized with {len(self.records)} verified images.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        img_id, img_path, label = self.records[idx]
        with Image.open(img_path) as raw:
            img = raw.convert("RGB")
            if img.size != (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE):
                img = img.resize((DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), Image.Resampling.BILINEAR)

        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = T.ToTensor()(img)

        return tensor, label, img_id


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


def train_cnn_experiment(
    experiment_name: str,
    train_df_or_path: Union[pd.DataFrame, Path, str],
    checkpoint_save_path: Path,
    output_dir: Path,
    train_img_dir: Path = PROJECT_ROOT / "data" / "processed" / "train",
    fallback_img_dirs: Optional[List[Path]] = None,
    batch_size: int = 16,
    num_workers: int = 2,
    stage1_epochs: int = 3,
    stage2_epochs: int = 12,
    lr_stage1: float = 5e-4,
    lr_stage2: float = 3e-5,
    early_stopping_patience: int = 5,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """Runs complete 2-stage training and returns full performance metrics."""
    set_seed(random_seed)
    checkpoint_save_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"=== Starting CNN Training: {experiment_name} on {device} ===")

    # Load Train Data
    if isinstance(train_df_or_path, (str, Path)):
        train_df = pd.read_csv(train_df_or_path)
    else:
        train_df = train_df_or_path.copy()

    # Load Untouched Validation Data
    val_csv_path = PROJECT_ROOT / "data" / "splits" / "validation.csv"
    val_df = pd.read_csv(val_csv_path)
    val_img_dir = PROJECT_ROOT / "data" / "processed" / "validation"

    train_dataset = FlexibleRetinaDataset(
        df=train_df,
        primary_img_dir=train_img_dir,
        fallback_dirs=fallback_img_dirs,
        transform=get_train_augmentation_transforms(),
    )
    val_dataset = FlexibleRetinaDataset(
        df=val_df,
        primary_img_dir=val_img_dir,
        transform=get_validation_transforms(),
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

    # Initialize EfficientNet-B0 with frozen backbone for Stage 1
    model = build_efficientnet_b0(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()
    use_amp = (device.type == "cuda")
    scaler = GradScaler("cuda", enabled=use_amp)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_stage1,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)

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

        # Unfreeze for Stage 2
        if epoch == stage1_epochs + 1:
            logger.info("Unfreezing backbone for Stage 2 fine-tuning...")
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.features.parameters(), "lr": lr_stage2},
                {"params": model.backbone.classifier.parameters(), "lr": lr_stage1 * 0.5},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)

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

        # Checkpoint selection: based on lowest val loss or highest validation Macro F1/QWK
        is_best = False
        if val_loss < best_val_loss or (val_loss <= best_val_loss * 1.05 and val_f1 > best_val_f1):
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_val_qwk = val_qwk
            best_val_metrics = val_metrics_dict
            best_y_true = y_true_val
            best_y_pred = y_pred_val
            patience_counter = 0
            is_best = True

            payload = create_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                val_metric=val_f1,
                metric_name="macro_f1",
                model_name=experiment_name,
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
                logger.info(f"Early stopping triggered at epoch {epoch} (patience={early_stopping_patience})")
                break

    total_training_sec = time.time() - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2) if device.type == "cuda" else 0.0
    logger.info(f"Training completed in {total_training_sec:.1f}s | Peak VRAM: {peak_vram_mb:.1f} MB")

    # Save training history CSV
    history_df = pd.DataFrame(history)
    history_csv = output_dir / "training_history.csv"
    history_df.to_csv(history_csv, index=False)

    # Save metrics JSON
    metrics_summary = {
        "experiment_name": experiment_name,
        "training_duration_seconds": round(total_training_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "best_epoch_metrics": best_val_metrics,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_macro_f1": round(best_val_f1, 4),
        "best_val_qwk": round(best_val_qwk, 4),
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    # Generate curves
    epochs = [h["epoch"] for h in history]
    plt.figure(figsize=(8, 4), dpi=200)
    plt.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o", color="#1f77b4")
    plt.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s", color="#ff7f0e")
    plt.title(f"Loss Curves – {experiment_name}", fontsize=11, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    plt.figure(figsize=(8, 4), dpi=200)
    plt.plot(epochs, [h["val_acc"] for h in history], label="Val Accuracy", marker="o", color="#2ca02c")
    plt.plot(epochs, [h["val_macro_f1"] for h in history], label="Val Macro F1", marker="^", color="#d62728")
    plt.plot(epochs, [h["val_qwk"] for h in history], label="Val QWK", marker="d", color="#9467bd")
    plt.title(f"Validation Metrics vs Epochs – {experiment_name}", fontsize=11, fontweight="bold")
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
            title=f"Validation Confusion Matrix – {experiment_name}",
            normalize=True,
        )

    return metrics_summary
