"""
Attention Rollout and Visualization for Vision Transformers.
Specifically implemented for timm-based ViT-Tiny (vit_tiny_patch16_224.augreg_in21k_ft_in1k).

Mathematical reference:
Abnar, S., & Zuidema, W. (2020). Quantifying Attention Flow in Transformers.
Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020).
"""

from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import torch
import torch.nn as nn


class AttentionRollout:
    """Calculates Attention Rollout across transformer encoder layers for Vision Transformers.
    
    Attributes:
        model: Trained Vision Transformer model (RetinaViTTiny or timm VisionTransformer).
        device: Device on which inference is performed.
        head_fusion: How to aggregate multiple attention heads ('mean', 'max', or 'min').
        discard_ratio: Top percentage of attention weights to discard (default 0.0).
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        head_fusion: str = "mean",
        discard_ratio: float = 0.0,
    ) -> None:
        self.model = model
        self.device = device or (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio

        # Locate base VisionTransformer module
        if hasattr(model, "vit"):
            self.vit = model.vit
        elif hasattr(model, "model") and hasattr(model.model, "blocks"):
            self.vit = model.model
        else:
            self.vit = model

        if not hasattr(self.vit, "blocks"):
            raise ValueError("Provided model does not contain transformer 'blocks'.")

        self.blocks = self.vit.blocks
        self.num_layers = len(self.blocks)
        self.attentions: List[torch.Tensor] = []
        self.hooks = []

    def _register_hooks(self) -> None:
        """Registers forward hooks on the attention dropout layers to capture softmax attention maps."""
        self.attentions.clear()
        self.hooks.clear()

        for idx, block in enumerate(self.blocks):
            if hasattr(block, "attn") and hasattr(block.attn, "attn_drop"):
                def hook_fn(module, inp, out):
                    # inp[0] is the softmax attention map: (B, num_heads, N, N)
                    self.attentions.append(inp[0].detach())

                hook = block.attn.attn_drop.register_forward_hook(hook_fn)
                self.hooks.append(hook)
            else:
                raise AttributeError(f"Block {idx} does not contain attn.attn_drop module.")

    def _remove_hooks(self) -> None:
        """Removes all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    @torch.no_grad()
    def get_attention_maps(
        self,
        input_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Executes a forward pass and extracts attention weight matrices from all transformer blocks.
        
        Safely disables fused attention for extraction and guarantees restoration of original
        fused_attn flags and model training mode even if an exception occurs.
        
        Args:
            input_tensor: Input tensor of shape (B, 3, 224, 224).
            
        Returns:
            Tuple of (logits, list of attention tensors per layer).
        """
        # Save original model training state and fused_attn configuration
        was_training = self.model.training
        orig_fused_states = []
        for block in self.blocks:
            if hasattr(block, "attn") and hasattr(block.attn, "fused_attn"):
                orig_fused_states.append((block.attn, block.attn.fused_attn))
                block.attn.fused_attn = False
            else:
                orig_fused_states.append((getattr(block, "attn", None), None))

        self.model.eval()
        self._register_hooks()

        try:
            input_tensor = input_tensor.to(self.device)
            logits = self.model(input_tensor)
            # Copy captured attention tensors
            captured_attentions = [attn.clone() for attn in self.attentions]
        finally:
            self._remove_hooks()
            # Safely restore original fused_attn configuration
            for attn_mod, state in orig_fused_states:
                if attn_mod is not None and state is not None:
                    attn_mod.fused_attn = state
            # Restore original training mode
            if was_training:
                self.model.train()

        if len(captured_attentions) != self.num_layers:
            raise RuntimeError(
                f"Expected {self.num_layers} attention matrices, but captured {len(captured_attentions)}."
            )

        return logits, captured_attentions

    def compute_rollout(
        self,
        attention_matrices: List[torch.Tensor],
    ) -> np.ndarray:
        """Calculates attention rollout matrix across transformer layers.
        
        Args:
            attention_matrices: List of tensors, each of shape (1, num_heads, N, N).
            
        Returns:
            2D numpy array of shape (14, 14) representing normalized attention to image patches.
        """
        # We process the first sample in batch
        N = attention_matrices[0].shape[-1]
        rollout = torch.eye(N, device=self.device)

        for l_idx, attn in enumerate(attention_matrices):
            # attn shape: (1, num_heads, N, N) -> select sample 0
            attn_layer = attn[0].to(self.device)  # (num_heads, N, N)

            # Fuse multiple attention heads
            if self.head_fusion == "mean":
                attn_fused = attn_layer.mean(dim=0)  # (N, N)
            elif self.head_fusion == "max":
                attn_fused = attn_layer.max(dim=0)[0]
            elif self.head_fusion == "min":
                attn_fused = attn_layer.min(dim=0)[0]
            else:
                raise ValueError(f"Unsupported head_fusion: {self.head_fusion}")

            # Optional discard ratio: zero out lowest weights
            if self.discard_ratio > 0.0:
                flat = attn_fused.view(-1)
                k = int(flat.size(0) * self.discard_ratio)
                if k > 0:
                    val, _ = torch.kthvalue(flat, k)
                    attn_fused = torch.where(attn_fused < val, torch.zeros_like(attn_fused), attn_fused)

            # Account for residual connection: A_hat = 0.5 * A + 0.5 * I
            identity = torch.eye(N, device=self.device)
            attn_with_res = 0.5 * attn_fused + 0.5 * identity

            # Row normalization (ensure each row sums to 1)
            row_sums = attn_with_res.sum(dim=-1, keepdim=True)
            attn_with_res = attn_with_res / (row_sums + 1e-9)

            # Recursive matrix multiplication: R_l = A_hat_l * R_{l-1}
            rollout = torch.matmul(attn_with_res, rollout)

        # Extract CLS token row (index 0), discarding the CLS token self-attention (index 0)
        # Resulting vector has length 196 (corresponding to the 14x14 patches)
        cls_to_patches = rollout[0, 1:].detach().cpu().numpy()

        num_patches = len(cls_to_patches)
        grid_size = int(np.sqrt(num_patches))
        if grid_size * grid_size != num_patches:
            raise ValueError(f"Cannot reshape {num_patches} patches into a square grid.")

        attention_grid = cls_to_patches.reshape(grid_size, grid_size)

        # Min-max normalization of 14x14 grid
        grid_min = attention_grid.min()
        grid_max = attention_grid.max()
        if grid_max - grid_min > 1e-9:
            normalized_grid = (attention_grid - grid_min) / (grid_max - grid_min)
        else:
            normalized_grid = np.zeros_like(attention_grid)

        return normalized_grid

    def generate_heatmap(
        self,
        attention_grid: np.ndarray,
        target_size: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """Upsamples 14x14 attention grid to target resolution with bicubic interpolation.
        
        Args:
            attention_grid: 2D numpy array of shape (14, 14), values in [0, 1].
            target_size: Tuple of (height, width) for final heatmap.
            
        Returns:
            2D numpy array of shape target_size, clipped to [0, 1].
        """
        resized = cv2.resize(
            attention_grid,
            target_size,
            interpolation=cv2.INTER_CUBIC,
        )
        return np.clip(resized, 0.0, 1.0)

    @staticmethod
    def create_color_heatmap(
        normalized_heatmap: np.ndarray,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Converts a normalized [0, 1] 2D heatmap into an RGB color heatmap."""
        scaled = np.uint8(255 * normalized_heatmap)
        colored_bgr = cv2.applyColorMap(scaled, colormap)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        return colored_rgb

    @staticmethod
    def overlay_heatmap(
        original_image_rgb: np.ndarray,
        heatmap_rgb: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Blends original retinal image and colored heatmap.
        
        Args:
            original_image_rgb: uint8 RGB image of shape (H, W, 3).
            heatmap_rgb: uint8 RGB heatmap of shape (H, W, 3).
            alpha: Transparency weight for heatmap (0.0 = only original, 1.0 = only heatmap).
            
        Returns:
            uint8 RGB blended image of shape (H, W, 3).
        """
        if original_image_rgb.shape[:2] != heatmap_rgb.shape[:2]:
            heatmap_rgb = cv2.resize(
                heatmap_rgb,
                (original_image_rgb.shape[1], original_image_rgb.shape[0]),
            )

        blended = alpha * heatmap_rgb.astype(np.float32) + (1.0 - alpha) * original_image_rgb.astype(np.float32)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def explain_image(
        self,
        image_tensor: torch.Tensor,
        original_image_rgb: np.ndarray,
        target_size: Tuple[int, int] = (224, 224),
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> Dict[str, Union[int, float, np.ndarray]]:
        """End-to-end explanation pipeline for a single image.
        
        Args:
            image_tensor: Preprocessed tensor of shape (1, 3, 224, 224).
            original_image_rgb: Unnormalized uint8 RGB image (224, 224, 3).
            target_size: Output resolution.
            alpha: Overlay opacity.
            colormap: OpenCV colormap enum.
            
        Returns:
            Dictionary containing predicted_class, class_probabilities,
            attention_grid (14x14), heatmap_2d (224x224), heatmap_rgb, and overlay_rgb.
        """
        logits, attns = self.get_attention_maps(image_tensor)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        pred_class = int(np.argmax(probs))

        grid = self.compute_rollout(attns)
        heatmap_2d = self.generate_heatmap(grid, target_size=target_size)
        heatmap_rgb = self.create_color_heatmap(heatmap_2d, colormap=colormap)
        overlay_rgb = self.overlay_heatmap(original_image_rgb, heatmap_rgb, alpha=alpha)

        return {
            "predicted_class": pred_class,
            "probabilities": probs,
            "attention_grid_14x14": grid,
            "heatmap_2d": heatmap_2d,
            "heatmap_rgb": heatmap_rgb,
            "overlay_rgb": overlay_rgb,
        }
