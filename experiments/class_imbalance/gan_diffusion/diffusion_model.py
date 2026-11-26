"""Lightweight Conditional Denoising Diffusion Probabilistic Model (DDPM) for RetinaAI.

Designed for 128x128 retinal fundus image generation conditioned on DR severity grades (0 to 4).
Includes sinusoidal timestep embeddings, learned class embeddings, residual blocks,
and DDIM fast sampling capability for high-throughput generation within 6GB VRAM.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.constants import NUM_CLASSES


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal embeddings for diffusion timestep t."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.act = nn.SiLU()
        self.res = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = h + self.cond_proj(cond)[:, :, None, None]
        h = self.act(self.norm2(self.conv2(h)))
        return h + self.res(x)


class ConditionalUNet(nn.Module):
    """Simple, bulletproof 3-level U-Net for 128x128 images."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        num_classes: int = NUM_CLASSES,
        channel_mult: Optional[Tuple[int, ...]] = None,
    ):
        super().__init__()
        self.time_dim = base_channels * 4
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim),
        )
        self.class_embed = nn.Embedding(num_classes, self.time_dim)

        c1 = base_channels       # 32
        c2 = base_channels * 2   # 64
        c3 = base_channels * 4   # 128

        # Encoder
        self.init_conv = nn.Conv2d(in_channels, c1, 3, padding=1)  # (B, 32, 128, 128)
        self.down1 = ConvBlock(c1, c1, self.time_dim)              # (B, 32, 128, 128)
        self.pool1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)     # (B, 64, 64, 64)

        self.down2 = ConvBlock(c2, c2, self.time_dim)              # (B, 64, 64, 64)
        self.pool2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)     # (B, 128, 32, 32)

        # Bottleneck
        self.bot1 = ConvBlock(c3, c3, self.time_dim)               # (B, 128, 32, 32)
        self.bot2 = ConvBlock(c3, c3, self.time_dim)               # (B, 128, 32, 32)

        # Decoder
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1) # (B, 64, 64, 64)
        self.dec2 = ConvBlock(c2 + c2, c2, self.time_dim)             # (B, 64, 64, 64)

        self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1) # (B, 32, 128, 128)
        self.dec1 = ConvBlock(c1 + c1, c1, self.time_dim)             # (B, 32, 128, 128)

        self.out_conv = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x: torch.Tensor, time: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond = self.time_embed(time) + self.class_embed(labels)

        # Encoder
        x0 = self.init_conv(x)      # (B, 32, 128, 128)
        d1 = self.down1(x0, cond)   # (B, 32, 128, 128) - skip 1
        p1 = self.pool1(d1)         # (B, 64, 64, 64)

        d2 = self.down2(p1, cond)   # (B, 64, 64, 64)   - skip 2
        p2 = self.pool2(d2)         # (B, 128, 32, 32)

        # Bottleneck
        b = self.bot1(p2, cond)
        b = self.bot2(b, cond)

        # Decoder
        u2 = self.up2(b)                                # (B, 64, 64, 64)
        m2 = self.dec2(torch.cat([u2, d2], dim=1), cond) # (B, 64, 64, 64)

        u1 = self.up1(m2)                               # (B, 32, 128, 128)
        m1 = self.dec1(torch.cat([u1, d1], dim=1), cond) # (B, 32, 128, 128)

        return self.out_conv(m1)


class GaussianDiffusion(nn.Module):
    """Gaussian Diffusion engine managing forward noise process and reverse sampling."""

    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 500,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        image_size: int = 128,
    ):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.image_size = image_size

        # Linear beta schedule
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer(
            "posterior_variance", betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    def compute_loss(self, x_start: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_size = x_start.shape[0]
        device = x_start.device
        t = torch.randint(0, self.timesteps, (batch_size,), device=device).long()
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.model(x_noisy, t, labels)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample_ddim(
        self,
        labels: torch.Tensor,
        num_inference_steps: int = 25,
    ) -> torch.Tensor:
        """Fast DDIM deterministic sampling for high-speed synthetic generation."""
        batch_size = labels.shape[0]
        device = labels.device
        img = torch.randn(batch_size, 3, self.image_size, self.image_size, device=device)

        step_ratio = self.timesteps // num_inference_steps
        time_steps = list(reversed(range(0, self.timesteps, step_ratio)))

        for i, t in enumerate(time_steps):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            pred_noise = self.model(img, t_tensor, labels)

            alpha_t = self.alphas_cumprod[t]
            t_prev = time_steps[i + 1] if i + 1 < len(time_steps) else -1
            alpha_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

            pred_x0 = (img - torch.sqrt(1.0 - alpha_t) * pred_noise) / torch.sqrt(alpha_t)
            pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

            dir_xt = torch.sqrt(1.0 - alpha_prev) * pred_noise
            img = torch.sqrt(alpha_prev) * pred_x0 + dir_xt

        img = (img + 1.0) / 2.0
        return torch.clamp(img, 0.0, 1.0)
