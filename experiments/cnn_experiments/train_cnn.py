"""Training engine for RetinaAI EfficientNet-B0 Diabetic Retinopathy classification."""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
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

from src.evaluation.metrics import compute_classification_metrics
from src.models.cnn_model import RetinaEfficientNetB0, build_efficientnet_b0
from src.models.model_loader import create_checkpoint_payload, save_checkpoint
from src.models.model_utils import (
    compute_balanced_class_weights,
    create_dataloaders,
)
from src.utils.constants import DEFAULT_IMAGE_SIZE, DEFAULT_RANDOM_SEED, DR_CLASS_NAMES, NUM_CLASSES
from src.utils.helpers import load_yaml, set_seed
from src.utils.logger import get_logger

logger = get_logger("TrainCNN")


def train_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float, float]:
    """Runs a single training epoch."""
    model.train()
    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, targets, _ in train_loader:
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

    epoch_loss = running_loss / len(train_loader.dataset)
    metrics = compute_classification_metrics(all_targets, all_preds)
    return epoch_loss, metrics["accuracy"], metrics["macro_f1"]


def validate_epoch(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float, float, float, Dict[str, Any], np.ndarray, np.ndarray]:
    """Runs validation and evaluates multi-class performance metrics."""
    model.eval()
    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, targets, _ in val_loader:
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

    val_loss = running_loss / len(val_loader.dataset)
    metrics = compute_classification_metrics(all_targets, all_preds)
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    return (
        val_loss,
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics["quadratic_weighted_kappa"],
        metrics,
        y_true,
        y_pred,
    )


def plot_training_curves(
    history: List[Dict[str, Any]],
    loss_curve_path: Path,
    acc_curve_path: Path,
    title_suffix: str = "",
) -> None:
    """Generates Loss and Accuracy/F1 curves over epochs."""
    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]
    train_accs = [h["train_acc"] for h in history]
    val_accs = [h["val_acc"] for h in history]
    val_macro_f1s = [h["val_macro_f1"] for h in history]
    val_qwks = [h.get("val_qwk", 0.0) for h in history]

    loss_curve_path.parent.mkdir(parents=True, exist_ok=True)
    acc_curve_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Loss Curve
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epochs, train_losses, label="Train Loss", marker="o", color="#2b5c8f", linewidth=2)
    plt.plot(epochs, val_losses, label="Val Loss", marker="s", color="#d95f02", linewidth=2)
    plt.title(f"Training and Validation Loss vs Epochs {title_suffix}", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10, fontweight="semibold")
    plt.ylabel("Cross-Entropy Loss", fontsize=10, fontweight="semibold")
    plt.legend(frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(loss_curve_path, dpi=300)
    plt.close()

    # 2. Accuracy & Macro F1 Curve
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(epochs, train_accs, label="Train Accuracy", marker="o", color="#2b5c8f", linewidth=2)
    plt.plot(epochs, val_accs, label="Val Accuracy", marker="s", color="#3e8e7e", linewidth=2)
    plt.plot(epochs, val_macro_f1s, label="Val Macro F1", marker="^", color="#d95f02", linewidth=2, linestyle="--")
    plt.plot(epochs, val_qwks, label="Val QWK", marker="d", color="#7570b3", linewidth=2, linestyle=":")
    plt.title(f"Classification Performance vs Epochs {title_suffix}", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10, fontweight="semibold")
    plt.ylabel("Score (0.0 to 1.0)", fontsize=10, fontweight="semibold")
    plt.ylim(0.0, 1.05)
    plt.legend(loc="lower right", frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(acc_curve_path, dpi=300)
    plt.close()


def run_experiment(
    exp_config: Dict[str, Any],
    common_config: Dict[str, Any],
    checkpoints_dir: Path = Path("checkpoints/cnn"),
    outputs_training_dir: Path = Path("outputs/training"),
) -> Dict[str, Any]:
    """Executes a single CNN training experiment."""
    exp_name = exp_config["name"]
    logger.info("=" * 70)
    logger.info(f"Starting Experiment: {exp_name}")
    logger.info(f"Description: {exp_config.get('description', '')}")
    logger.info("=" * 70)

    # 1. Setup seed and device
    seed = common_config.get("random_seed", DEFAULT_RANDOM_SEED)
    set_seed(seed)

    device_str = common_config.get("device", "cuda")
    if device_str == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(device_str)
    logger.info(f"Using compute device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU Model: {torch.cuda.get_device_name(0)} | Initial Allocated: {torch.cuda.memory_allocated(0)/(1024**2):.1f} MB")

    # 2. DataLoaders
    batch_size = common_config.get("batch_size", 8)
    num_workers = common_config.get("num_workers", 2)
    is_raw = exp_config.get("is_raw", False)

    train_loader, val_loader = create_dataloaders(
        splits_dir=PROJECT_ROOT / "data/splits",
        processed_dir=PROJECT_ROOT / "data/processed",
        batch_size=batch_size,
        num_workers=num_workers,
        is_raw=is_raw,
        raw_images_dir=PROJECT_ROOT / "data/raw/train_images" if is_raw else None,
    )

    # 3. Model Architecture
    freeze_backbone = exp_config.get("freeze_backbone", True)
    model = build_efficientnet_b0(
        num_classes=NUM_CLASSES,
        pretrained=common_config.get("pretrained", True),
        dropout=0.2,
        freeze_backbone=freeze_backbone,
    ).to(device)

    # 4. Criterion / Loss Function
    if exp_config.get("class_weighted", False):
        weights = compute_balanced_class_weights(PROJECT_ROOT / "data/splits/train.csv").to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        logger.info("Using Balanced Class-Weighted Cross-Entropy Loss.")
    else:
        criterion = nn.CrossEntropyLoss()
        logger.info("Using Standard Cross-Entropy Loss.")

    # 5. Training Parameters
    weight_decay = common_config.get("weight_decay", 1e-4)
    use_amp = common_config.get("mixed_precision", True) and (device.type == "cuda")
    scaler = GradScaler("cuda", enabled=use_amp)

    # Two-stage configuration
    unfreeze_stage2 = exp_config.get("unfreeze_stage2", False)
    stage1_epochs = exp_config.get("stage1_epochs", exp_config.get("epochs", 10))
    stage2_epochs = exp_config.get("stage2_epochs", 0) if unfreeze_stage2 else 0
    total_epochs = stage1_epochs + stage2_epochs

    lr_stage1 = exp_config.get("stage1_lr", exp_config.get("learning_rate", 1e-4))
    lr_stage2 = exp_config.get("stage2_lr", 3e-5)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_stage1,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )

    # Tracking metrics
    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_val_f1 = 0.0
    best_val_metrics: Dict[str, Any] = {}
    best_y_true: Optional[np.ndarray] = None
    best_y_pred: Optional[np.ndarray] = None
    patience = exp_config.get("early_stopping_patience", 5)
    patience_counter = 0

    best_checkpoint_path = checkpoints_dir / f"{exp_name}_best.pth"
    final_checkpoint_path = checkpoints_dir / f"{exp_name}_final.pth"

    start_time = time.time()

    # === TRAINING LOOP ===
    for epoch in range(1, total_epochs + 1):
        epoch_start = time.time()

        # Handle Stage 2 unfreezing transition
        if unfreeze_stage2 and epoch == (stage1_epochs + 1):
            logger.info("=" * 60)
            logger.info(f"TRANSITIONING TO STAGE 2 FINE-TUNING at Epoch {epoch}")
            logger.info("=" * 60)
            model.unfreeze_backbone()
            # Differential learning rates: lower for backbone, higher for head
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.features.parameters(), "lr": lr_stage2},
                {"params": model.backbone.classifier.parameters(), "lr": lr_stage1 * 0.5},
            ], weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
            )

        # Train one epoch
        train_loss, train_acc, train_f1 = train_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )

        # Validate one epoch
        val_loss, val_acc, val_f1, val_qwk, val_metrics_dict, y_true_val, y_pred_val = validate_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_duration = time.time() - epoch_start

        logger.info(
            f"Epoch [{epoch:02d}/{total_epochs:02d}] ({epoch_duration:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} QWK: {val_qwk:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "train_macro_f1": round(train_f1, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "val_qwk": round(val_qwk, 4),
            "lr": current_lr,
            "duration_s": round(epoch_duration, 2),
        }
        history.append(epoch_record)

        # Early stopping & best model checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_val_metrics = val_metrics_dict
            best_y_true = y_true_val
            best_y_pred = y_pred_val
            patience_counter = 0

            checkpoint_payload = create_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                val_metric=val_f1,
                metric_name="macro_f1",
                training_config={**common_config, **exp_config},
            )
            save_checkpoint(checkpoint_payload, best_checkpoint_path)
            # If this is the primary fine-tuned or class-weighted model, mirror to best_model.pth
            if exp_name in ["Exp2_FineTuned_Full", "Exp3_Class_Weighted"]:
                save_checkpoint(checkpoint_payload, checkpoints_dir / "best_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered after {patience} epochs with no val_loss improvement.")
                break

    total_training_time = time.time() - start_time
    logger.info(f"Experiment {exp_name} finished in {total_training_time:.1f}s across {len(history)} epochs.")

    # Save final model checkpoint
    final_payload = create_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        epoch=len(history),
        val_loss=history[-1]["val_loss"],
        val_metric=history[-1]["val_macro_f1"],
        metric_name="macro_f1",
        training_config={**common_config, **exp_config},
    )
    save_checkpoint(final_payload, final_checkpoint_path)
    if exp_name in ["Exp2_FineTuned_Full", "Exp3_Class_Weighted"]:
        save_checkpoint(final_payload, checkpoints_dir / "final_model.pth")

    # Save history CSV and plots
    df_history = pd.DataFrame(history)
    history_csv = outputs_training_dir / f"{exp_name}_history.csv"
    outputs_training_dir.mkdir(parents=True, exist_ok=True)
    df_history.to_csv(history_csv, index=False)
    if exp_name in ["Exp2_FineTuned_Full", "Exp3_Class_Weighted"]:
        df_history.to_csv(outputs_training_dir / "cnn_training_history.csv", index=False)

    loss_curve_path = outputs_training_dir / f"{exp_name}_loss_curve.png"
    acc_curve_path = outputs_training_dir / f"{exp_name}_accuracy_curve.png"
    plot_training_curves(history, loss_curve_path, acc_curve_path, title_suffix=f"({exp_name})")
    if exp_name in ["Exp2_FineTuned_Full", "Exp3_Class_Weighted"]:
        plot_training_curves(
            history,
            outputs_training_dir / "cnn_loss_curve.png",
            outputs_training_dir / "cnn_accuracy_curve.png",
            title_suffix="(EfficientNet-B0)",
        )

    summary_result = {
        "experiment_name": exp_name,
        "description": exp_config.get("description", ""),
        "epochs_completed": len(history),
        "total_time_seconds": round(total_training_time, 2),
        "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
        "val_loss": round(best_val_loss, 4),
        "accuracy": best_val_metrics.get("accuracy", 0.0),
        "macro_f1": best_val_metrics.get("macro_f1", 0.0),
        "quadratic_weighted_kappa": best_val_metrics.get("quadratic_weighted_kappa", 0.0),
        "weighted_f1": best_val_metrics.get("weighted_f1", 0.0),
        "best_metrics": best_val_metrics,
        "y_true": best_y_true.tolist() if best_y_true is not None else [],
        "y_pred": best_y_pred.tolist() if best_y_pred is not None else [],
    }

    return summary_result


def main():
    parser = argparse.ArgumentParser(description="RetinaAI CNN Training Engine")
    parser.add_argument("--config", type=str, default="experiments/cnn_experiments/experiment_config.yaml", help="Path to config file")
    parser.add_argument("--experiment", type=str, default="class_weighted", choices=["baseline", "finetuned", "class_weighted", "raw_comparison", "all"], help="Experiment to run")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs for quick runs")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    cfg = load_yaml(config_path)
    common_cfg = cfg["common"]
    exp_configs = cfg["experiments"]

    checkpoints_dir = PROJECT_ROOT / "checkpoints/cnn"
    outputs_training_dir = PROJECT_ROOT / "outputs/training"

    exps_to_run = list(exp_configs.keys()) if args.experiment == "all" else [args.experiment]
    results = []

    for exp_key in exps_to_run:
        exp_c = exp_configs[exp_key]
        if args.epochs is not None:
            if "stage1_epochs" in exp_c:
                exp_c["stage1_epochs"] = min(2, args.epochs)
                exp_c["stage2_epochs"] = max(1, args.epochs - exp_c["stage1_epochs"])
            else:
                exp_c["epochs"] = args.epochs

        res = run_experiment(
            exp_config=exp_c,
            common_config=common_cfg,
            checkpoints_dir=checkpoints_dir,
            outputs_training_dir=outputs_training_dir,
        )
        results.append(res)

    logger.info("All requested experiments completed.")


if __name__ == "__main__":
    main()
