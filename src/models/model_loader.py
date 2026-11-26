"""Utilities for saving, loading, and packaging RetinaAI model checkpoints."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import torch

from src.models.cnn_model import RetinaEfficientNetB0, build_efficientnet_b0
from src.models.vit_model import RetinaViTTiny, build_vit_tiny
from src.utils.constants import DEFAULT_IMAGE_SIZE, DR_CLASS_MAPPING, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("ModelLoader")


def save_checkpoint(
    checkpoint_dict: Dict[str, Any],
    filepath: Union[str, Path],
) -> None:
    """Saves a training checkpoint dictionary safely to disk.
    
    Args:
        checkpoint_dict: Dictionary containing state dicts and training metadata.
        filepath: Target destination path (.pth).
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_dict, str(path))
    logger.info(f"Checkpoint successfully saved to {path}")


def load_checkpoint(
    filepath: Union[str, Path],
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Loads a checkpoint file and restores model and optimizer states if provided.
    
    Args:
        filepath: Path to checkpoint (.pth).
        model: Optional model instance to load weights into.
        optimizer: Optional optimizer to restore state into.
        device: Device to map weights onto ('cpu', 'cuda', etc.).
        
    Returns:
        Loaded checkpoint dictionary.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    checkpoint = torch.load(str(path), map_location=device, weights_only=False)

    if model is not None and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        logger.info(f"Restored model weights from {path.name}")

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("Restored optimizer state")

    return checkpoint


def load_trained_cnn(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> RetinaEfficientNetB0:
    """Convenience factory function for downstream Diagnosis Agent and inference.
    
    Loads architecture, instantiates weights, and sets model to evaluation mode.
    """
    path = Path(checkpoint_path)
    checkpoint = load_checkpoint(path, device=device)

    num_classes = checkpoint.get("num_classes", NUM_CLASSES)
    model = build_efficientnet_b0(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info(f"Loaded trained CNN model from {path.name} onto {device} (eval mode).")
    return model


def load_trained_vit(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> RetinaViTTiny:
    """Convenience factory function for ViT-Tiny evaluation and inference."""
    path = Path(checkpoint_path)
    checkpoint = load_checkpoint(path, device=device)

    num_classes = checkpoint.get("num_classes", NUM_CLASSES)
    model = build_vit_tiny(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info(f"Loaded trained ViT-Tiny model from {path.name} onto {device} (eval mode).")
    return model


def create_checkpoint_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    val_metric: float,
    metric_name: str = "macro_f1",
    model_name: str = "efficientnet_b0",
    training_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assembles a standard, fully-documented checkpoint dictionary."""
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": val_loss,
        "best_val_metric": val_metric,
        "primary_metric_name": metric_name,
        "model_architecture": model_name,
        "num_classes": NUM_CLASSES,
        "class_mapping": DR_CLASS_MAPPING,
        "input_size": DEFAULT_IMAGE_SIZE,
        "normalization": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "training_config": training_config or {},
    }
