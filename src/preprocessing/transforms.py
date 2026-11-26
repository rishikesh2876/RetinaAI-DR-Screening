"""Data transformation and tensor normalization pipelines for RetinaAI."""

from typing import List, Optional, Tuple, Union
import torch
import torchvision.transforms as T
from PIL import Image

from src.utils.constants import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_inference_transforms(
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> T.Compose:
    """Returns deterministic PyTorch tensor transformation pipeline with ImageNet normalization.
    
    Transforms a PIL Image or uint8 array into a normalized torch.FloatTensor of shape (3, H, W).
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_tensor_transforms(
    image_size: int = DEFAULT_IMAGE_SIZE,
    is_training: bool = False,
) -> T.Compose:
    """Returns tensor transforms for training or evaluation.
    
    Note: For Milestone 2, augmentations are disabled to keep preprocessing deterministic.
    Data augmentation for model training is configured in subsequent milestones.
    """
    if is_training:
        # Conservative augmentations reserved for training experiments
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return get_inference_transforms(image_size=image_size)


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> torch.Tensor:
    """Reverses ImageNet normalization on a tensor for visualization.
    
    Args:
        tensor: Normalized tensor of shape (3, H, W) or (B, 3, H, W).
        mean: List of channel means (defaults to ImageNet).
        std: List of channel standard deviations (defaults to ImageNet).
        
    Returns:
        Denormalized tensor with values in [0, 1].
    """
    mean_val = mean or IMAGENET_MEAN
    std_val = std or IMAGENET_STD

    # Ensure tensors match device and shape
    device = tensor.device
    mean_t = torch.tensor(mean_val, device=device).view(-1, 1, 1)
    std_t = torch.tensor(std_val, device=device).view(-1, 1, 1)

    if tensor.dim() == 4:
        mean_t = mean_t.unsqueeze(0)
        std_t = std_t.unsqueeze(0)

    denorm = tensor * std_t + mean_t
    return torch.clamp(denorm, 0.0, 1.0)
