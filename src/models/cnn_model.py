"""EfficientNet-B0 CNN model architecture for Diabetic Retinopathy classification."""

from typing import Optional, Union
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.utils.constants import NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("CNNModel")


class RetinaEfficientNetB0(nn.Module):
    """Pretrained EfficientNet-B0 adapted for 5-grade Diabetic Retinopathy screening."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.2,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.dropout = dropout

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)

        # In features for EfficientNet-B0 final linear layer is 1280
        in_features = self.backbone.classifier[1].in_features

        # Replace 1000-class ImageNet classifier with DR severity classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features=in_features, out_features=num_classes),
        )

        if freeze_backbone:
            self.freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw unnormalized logits of shape (B, num_classes)."""
        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """Freezes all feature extractor convolutional weights (Stage 1 transfer learning)."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        # Ensure classifier remains trainable
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True
        logger.info("EfficientNet-B0 feature extractor backbone FROZEN.")

    def unfreeze_backbone(self) -> None:
        """Unfreezes all parameters across the entire network (Stage 2 fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("EfficientNet-B0 entire network UNFROZEN for fine-tuning.")

    def unfreeze_top_blocks(self, num_blocks: int = 3) -> None:
        """Unfreezes only the last `num_blocks` stages of the feature extractor.
        
        Args:
            num_blocks: Number of trailing feature blocks in self.backbone.features to unfreeze.
        """
        # First freeze all features
        for param in self.backbone.features.parameters():
            param.requires_grad = False

        # Unfreeze trailing blocks
        total_stages = len(self.backbone.features)
        start_idx = max(0, total_stages - num_blocks)
        for stage in self.backbone.features[start_idx:]:
            for param in stage.parameters():
                param.requires_grad = True

        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

        logger.info(f"Unfroze last {num_blocks} feature stages (stages {start_idx} to {total_stages - 1}).")

    def count_parameters(self) -> dict:
        """Returns total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": total - trainable,
        }


def build_efficientnet_b0(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
    freeze_backbone: bool = False,
) -> RetinaEfficientNetB0:
    """Factory function initializing configured EfficientNet-B0 model."""
    model = RetinaEfficientNetB0(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
    )
    param_counts = model.count_parameters()
    logger.info(
        f"Initialized EfficientNet-B0 (Pretrained={pretrained}, Classes={num_classes}) | "
        f"Trainable: {param_counts['trainable_parameters']:,} / Total: {param_counts['total_parameters']:,}"
    )
    return model
