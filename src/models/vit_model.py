"""Vision Transformer Tiny (ViT-Tiny) architecture for Diabetic Retinopathy screening."""

from typing import Dict, Optional, Union
import timm
import torch
import torch.nn as nn

from src.utils.constants import NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("ViTModel")

VIT_TINY_MODEL_NAME = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"


class RetinaViTTiny(nn.Module):
    """Pretrained Vision Transformer Tiny (ViT-Tiny/16) adapted for 5-grade DR classification.
    
    Architecture Details:
        - Backbone: vit_tiny_patch16_224 (timm / Google AugReg in21k fine-tuned on ImageNet-1k)
        - Patch Size: 16 x 16 (196 patches for 224 x 224 input)
        - Embedding Dimension: 192
        - Depth: 12 Transformer Encoder layers
        - Attention Heads: 3 (dimension 64 per head)
        - Total Parameters: ~5.5M
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.0,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.model_name = VIT_TINY_MODEL_NAME

        # Instantiate pretrained model from timm
        self.vit = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )

        if freeze_backbone:
            self.freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized logits of shape (batch_size, num_classes)."""
        return self.vit(x)

    def freeze_backbone(self) -> None:
        """Freezes patch embedding, position embeddings, and transformer blocks (Stage 1)."""
        for name, param in self.vit.named_parameters():
            if "head" not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
        logger.info("ViT-Tiny backbone FROZEN (classification head active).")

    def unfreeze_backbone(self) -> None:
        """Unfreezes all parameters across the entire ViT-Tiny model (Stage 2 fine-tuning)."""
        for param in self.vit.parameters():
            param.requires_grad = True
        logger.info("ViT-Tiny entire model UNFROZEN for fine-tuning.")

    def unfreeze_top_blocks(self, num_blocks: int = 4) -> None:
        """Unfreezes only the last `num_blocks` transformer encoder blocks and head."""
        # First freeze all
        for param in self.vit.parameters():
            param.requires_grad = False

        # Unfreeze trailing blocks in self.vit.blocks
        total_blocks = len(self.vit.blocks)
        start_idx = max(0, total_blocks - num_blocks)
        for i in range(start_idx, total_blocks):
            for param in self.vit.blocks[i].parameters():
                param.requires_grad = True

        # Unfreeze norm and head
        if hasattr(self.vit, "norm") and self.vit.norm is not None:
            for param in self.vit.norm.parameters():
                param.requires_grad = True
        for param in self.vit.head.parameters():
            param.requires_grad = True

        logger.info(f"Unfroze last {num_blocks} ViT blocks ({start_idx} to {total_blocks - 1}) + head.")

    def count_parameters(self) -> Dict[str, int]:
        """Returns total, trainable, and frozen parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": total - trainable,
        }


def build_vit_tiny(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.0,
    freeze_backbone: bool = False,
) -> RetinaViTTiny:
    """Factory function for initializing RetinaViTTiny."""
    model = RetinaViTTiny(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
    )
    counts = model.count_parameters()
    logger.info(
        f"Initialized ViT-Tiny ({VIT_TINY_MODEL_NAME}, Classes={num_classes}) | "
        f"Trainable: {counts['trainable_parameters']:,} / Total: {counts['total_parameters']:,}"
    )
    return model
