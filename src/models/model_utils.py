"""Dataset, DataLoader, transform, and class-weighting utilities for RetinaAI."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from src.preprocessing.image_preprocessing import preprocess_image
from src.utils.constants import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
)
from src.utils.logger import get_logger

logger = get_logger("ModelUtils")


class RetinaDataset(Dataset):
    """PyTorch Dataset for retinal fundus images and diabetic retinopathy severity labels."""

    def __init__(
        self,
        df_or_csv: Union[pd.DataFrame, str, Path],
        img_dir: Union[str, Path],
        transform: Optional[T.Compose] = None,
        is_raw: bool = False,
        target_size: int = DEFAULT_IMAGE_SIZE,
    ):
        """
        Args:
            df_or_csv: DataFrame or path to CSV with 'id_code' and 'diagnosis'.
            img_dir: Directory containing image files.
            transform: Optional torchvision transform to apply.
            is_raw: If True, indicates images are raw and need on-the-fly preprocessing.
            target_size: Target image dimensions (default 224).
        """
        if isinstance(df_or_csv, (str, Path)):
            self.df = pd.read_csv(df_or_csv)
        else:
            self.df = df_or_csv.copy()

        self.img_dir = Path(img_dir)
        self.transform = transform
        self.is_raw = is_raw
        self.target_size = target_size

        # Verify required columns
        if "id_code" not in self.df.columns or "diagnosis" not in self.df.columns:
            raise ValueError("Dataset CSV must contain 'id_code' and 'diagnosis' columns.")

        # Filter out records where image file is absent
        self.records = []
        missing_count = 0
        for _, row in self.df.iterrows():
            img_id = str(row["id_code"])
            label = int(row["diagnosis"])
            
            # Check for direct image_path column (e.g. in DDPM-balanced dataset)
            if "image_path" in row and pd.notna(row["image_path"]):
                p = Path(row["image_path"])
                if p.is_file():
                    self.records.append((img_id, p, label))
                    continue

            # Otherwise resolve against self.img_dir
            img_path = self.img_dir / f"{img_id}.png"
            if img_path.is_file():
                self.records.append((img_id, img_path, label))
            else:
                missing_count += 1

        if missing_count > 0:
            logger.warning(f"RetinaDataset: {missing_count} images were missing from {self.img_dir}")

        logger.info(f"Initialized RetinaDataset with {len(self.records)} verified images from {self.img_dir.name}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        img_id, img_path, label = self.records[idx]

        try:
            if self.is_raw:
                # On-the-fly preprocessing for raw comparison ablation
                img = preprocess_image(img_path, target_size=(self.target_size, self.target_size))
            else:
                # Preprocessed images are already cropped and resized to 224x224 RGB PNG
                with Image.open(img_path) as raw:
                    img = raw.convert("RGB")
                    if img.size != (self.target_size, self.target_size):
                        img = img.resize((self.target_size, self.target_size), Image.Resampling.BILINEAR)
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {e}")
            # Fallback to zero image
            img = Image.new("RGB", (self.target_size, self.target_size), (0, 0, 0))

        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = T.ToTensor()(img)

        return tensor, label, img_id


def get_train_augmentation_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> T.Compose:
    """Returns conservative training augmentations for retinal fundus images.
    
    Includes horizontal/vertical flips, minor rotation (<=15 deg), and mild color jitter.
    Converts to tensor and applies ImageNet normalization exactly once.
    """
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_validation_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> T.Compose:
    """Returns deterministic evaluation transform: ToTensor + ImageNet normalization."""
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


def get_vit_train_augmentation_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> T.Compose:
    """Returns training augmentations for ViT with [-1, 1] normalization matching timm ViT-Tiny."""
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(mean=VIT_MEAN, std=VIT_STD),
    ])


def get_vit_validation_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> T.Compose:
    """Returns deterministic evaluation transform for ViT: ToTensor + ViT normalization."""
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=VIT_MEAN, std=VIT_STD),
    ])


def compute_balanced_class_weights(
    train_csv_path: Union[str, Path],
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Computes balanced inverse-frequency class weights exclusively from the training split.
    
    Formula: w_c = N / (K * N_c)
    
    Args:
        train_csv_path: Path to training split CSV.
        num_classes: Total number of severity categories (default 5).
        
    Returns:
        torch.FloatTensor of shape (num_classes,) suitable for nn.CrossEntropyLoss(weight=weights).
    """
    df = pd.read_csv(train_csv_path)
    total_samples = len(df)
    counts = df["diagnosis"].value_counts().to_dict()

    weights = []
    logger.info("Computing balanced class weights from training split:")
    for c in range(num_classes):
        count_c = counts.get(c, 0)
        if count_c > 0:
            w = total_samples / (num_classes * count_c)
        else:
            w = 1.0
        weights.append(w)
        logger.info(f"  Class {c} (N={count_c}): Weight = {w:.4f}")

    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    # Normalize weights so mean is 1.0
    weights_tensor = weights_tensor / weights_tensor.mean()
    logger.info(f"Normalized class weights: {weights_tensor.tolist()}")
    return weights_tensor


def create_dataloaders(
    splits_dir: Union[str, Path] = "data/splits",
    processed_dir: Union[str, Path] = "data/processed",
    batch_size: int = 8,
    num_workers: int = 2,
    is_raw: bool = False,
    raw_images_dir: Optional[Union[str, Path]] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Creates PyTorch DataLoaders for train and validation splits.
    
    Args:
        splits_dir: Directory containing train.csv and validation.csv.
        processed_dir: Directory containing processed/train and processed/validation.
        batch_size: Mini-batch size (default 8 for 6GB VRAM GPU).
        num_workers: Multi-processing data loading workers.
        is_raw: If True, reads from raw_images_dir and preprocesses on the fly.
        raw_images_dir: Directory containing raw train images.
    """
    splits_dir = Path(splits_dir)
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "validation.csv"

    if is_raw:
        if raw_images_dir is None:
            raise ValueError("raw_images_dir must be specified when is_raw=True")
        train_img_dir = Path(raw_images_dir)
        val_img_dir = Path(raw_images_dir)
    else:
        processed_dir = Path(processed_dir)
        train_img_dir = processed_dir / "train"
        val_img_dir = processed_dir / "validation"

    train_transform = get_train_augmentation_transforms()
    val_transform = get_validation_transforms()

    train_dataset = RetinaDataset(
        df_or_csv=train_csv,
        img_dir=train_img_dir,
        transform=train_transform,
        is_raw=is_raw,
    )

    val_dataset = RetinaDataset(
        df_or_csv=val_csv,
        img_dir=val_img_dir,
        transform=val_transform,
        is_raw=is_raw,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=False,
    )

    logger.info(
        f"DataLoaders created | Train: {len(train_dataset)} samples ({len(train_loader)} batches) | "
        f"Val: {len(val_dataset)} samples ({len(val_loader)} batches) | Batch Size: {batch_size}"
    )

    return train_loader, val_loader
