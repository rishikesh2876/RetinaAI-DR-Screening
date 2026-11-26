"""Training Pipeline for Conditional DDPM on APTOS 2019 Retinal Fundus Images.

Trains a lightweight Conditional U-Net on 128x128 retinal images conditioned on DR grade.
Includes mixed-precision (AMP), loss tracking, and feasibility verification.
"""

from pathlib import Path
import sys
import time
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.class_imbalance.gan_diffusion.diffusion_model import ConditionalUNet, GaussianDiffusion
from src.utils.constants import DEFAULT_RANDOM_SEED, NUM_CLASSES
from src.utils.helpers import set_seed
from src.utils.logger import get_logger

logger = get_logger("TrainDiffusion")


class DiffusionFundusDataset(Dataset):
    """Loads training split fundus images resized to 128x128 normalized to [-1, 1]."""

    def __init__(self, train_csv_path: Path, img_dir: Path, img_size: int = 128):
        self.df = pd.read_csv(train_csv_path)
        self.img_dir = Path(img_dir)
        self.img_size = img_size
        self.records = []

        for _, row in self.df.iterrows():
            img_id = str(row["id_code"])
            label = int(row["diagnosis"])
            p = self.img_dir / f"{img_id}.png"
            if p.is_file():
                self.records.append((p, label))

        logger.info(f"Loaded {len(self.records)} images for diffusion training.")
        self.transform = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Map to [-1, 1]
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        p, label = self.records[idx]
        with Image.open(p) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, label


def train_diffusion(
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 2e-4,
    timesteps: int = 500,
    img_size: int = 128,
    random_seed: int = DEFAULT_RANDOM_SEED,
):
    set_seed(random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Initializing Conditional DDPM on {device} (Resolution: {img_size}x{img_size})...")

    # Paths
    train_csv = PROJECT_ROOT / "data" / "splits" / "train.csv"
    img_dir = PROJECT_ROOT / "data" / "processed" / "train"
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / "class_imbalance" / "gan_diffusion"
    output_dir = PROJECT_ROOT / "outputs" / "class_imbalance" / "gan_diffusion"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = DiffusionFundusDataset(train_csv, img_dir, img_size=img_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    unet = ConditionalUNet(
        in_channels=3,
        out_channels=3,
        base_channels=32,
        num_classes=NUM_CLASSES,
        channel_mult=(1, 2, 4),
    ).to(device)

    diffusion = GaussianDiffusion(
        model=unet,
        timesteps=timesteps,
        image_size=img_size,
    ).to(device)

    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = (device.type == "cuda")
    scaler = GradScaler("cuda", enabled=use_amp)

    logger.info(f"Conditional U-Net parameter count: {sum(p.numel() for p in unet.parameters()):,}")
    logger.info("Running Feasibility Check (Initial Batch)...")

    # Feasibility test
    sample_imgs, sample_labels = next(iter(loader))
    sample_imgs = sample_imgs.to(device)
    sample_labels = sample_labels.to(device)
    test_loss = diffusion.compute_loss(sample_imgs, sample_labels)
    peak_mem_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2) if device.type == "cuda" else 0.0
    logger.info(f"Feasibility Test Passed! Initial Loss: {test_loss.item():.4f} | VRAM: {peak_mem_mb:.1f} MB")

    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        diffusion.train()
        running_loss = 0.0

        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()

            if use_amp:
                with autocast("cuda"):
                    loss = diffusion.compute_loss(images, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = diffusion.compute_loss(images, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(loader.dataset)
        epoch_sec = time.time() - epoch_start
        logger.info(f"[DDPM] Epoch [{epoch:02d}/{epochs:02d}] ({epoch_sec:.1f}s) | Diffusion MSE Loss: {epoch_loss:.5f}")

        history.append({
            "epoch": epoch,
            "loss": round(epoch_loss, 5),
            "duration_s": round(epoch_sec, 2),
        })

    total_time = time.time() - start_time
    logger.info(f"Diffusion Training Complete in {total_time:.1f}s.")

    # Save checkpoint
    checkpoint_payload = {
        "model_state_dict": unet.state_dict(),
        "diffusion_timesteps": timesteps,
        "image_size": img_size,
        "num_classes": NUM_CLASSES,
        "epochs": epochs,
        "final_loss": history[-1]["loss"],
    }
    ckpt_path = checkpoint_dir / "diffusion_checkpoint.pth"
    torch.save(checkpoint_payload, str(ckpt_path))
    logger.info(f"Saved diffusion checkpoint to {ckpt_path}")

    # Save history CSV and plot
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "diffusion_training_history.csv", index=False)

    plt.figure(figsize=(7, 4), dpi=200)
    plt.plot(history_df["epoch"], history_df["loss"], marker="o", color="#e377c2", linewidth=2)
    plt.title("Conditional DDPM Training Loss vs Epochs", fontsize=11, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Denoising MSE Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "diffusion_loss_curve.png")
    plt.close()
    logger.info(f"Saved loss curve to {output_dir / 'diffusion_loss_curve.png'}")


if __name__ == "__main__":
    train_diffusion()
