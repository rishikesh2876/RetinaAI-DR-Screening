"""Synthetic Retinal Image Generation Engine Using Conditional DDPM.

Calculates exact synthetic counts needed to balance minority DR classes up to the majority count
(Grade 0, N=1,263). Generates 3,753 total synthetic fundus images using DDIM fast sampling,
saving to data/processed/class_imbalance/gan_diffusion/synthetic_images/grade_{1..4}/.
"""

from pathlib import Path
import sys
import time
import pandas as pd
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.class_imbalance.gan_diffusion.diffusion_model import ConditionalUNet, GaussianDiffusion
from src.utils.constants import DEFAULT_RANDOM_SEED, DR_CLASS_MAPPING, NUM_CLASSES
from src.utils.helpers import set_seed
from src.utils.logger import get_logger

logger = get_logger("GenerateSyntheticImages")


def generate_synthetic_dataset(
    batch_size: int = 64,
    ddim_steps: int = 25,
    random_seed: int = DEFAULT_RANDOM_SEED,
):
    set_seed(random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Starting Synthetic Retinal Image Generation on {device} (DDIM Steps={ddim_steps})...")

    # 1. Determine targets from training split
    train_csv = PROJECT_ROOT / "data" / "splits" / "train.csv"
    train_df = pd.read_csv(train_csv)
    class_counts = train_df["diagnosis"].value_counts().sort_index().to_dict()
    majority_count = max(class_counts.values())  # Grade 0: 1263
    logger.info(f"Class counts in training split: {class_counts}")
    logger.info(f"Majority target count: {majority_count}")

    # 2. Load trained DDPM model
    ckpt_path = PROJECT_ROOT / "checkpoints" / "class_imbalance" / "gan_diffusion" / "diffusion_checkpoint.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Diffusion checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    img_size = ckpt.get("image_size", 128)
    timesteps = ckpt.get("diffusion_timesteps", 500)

    unet = ConditionalUNet(
        in_channels=3,
        out_channels=3,
        base_channels=32,
        num_classes=NUM_CLASSES,
        channel_mult=(1, 2, 4),
    ).to(device)
    unet.load_state_dict(ckpt["model_state_dict"])
    unet.eval()

    diffusion = GaussianDiffusion(model=unet, timesteps=timesteps, image_size=img_size).to(device)

    # 3. Generate required synthetic images per grade
    base_synth_dir = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "synthetic_images"
    metadata_records = []
    total_generated = 0
    start_time = time.time()

    for grade in range(NUM_CLASSES):
        curr_count = class_counts.get(grade, 0)
        needed = max(0, majority_count - curr_count)
        grade_dir = base_synth_dir / f"grade_{grade}"
        grade_dir.mkdir(parents=True, exist_ok=True)

        if needed == 0:
            logger.info(f"Grade {grade} ({DR_CLASS_MAPPING[grade]}): {curr_count} images (No synthetic needed).")
            continue

        logger.info(f"Grade {grade} ({DR_CLASS_MAPPING[grade]}): Current={curr_count}, Target={majority_count} -> Generating {needed} synthetic images...")
        generated_for_grade = 0

        while generated_for_grade < needed:
            current_batch = min(batch_size, needed - generated_for_grade)
            labels_tensor = torch.full((current_batch,), grade, device=device, dtype=torch.long)

            # DDIM fast deterministic sampling
            with torch.no_grad():
                samples = diffusion.sample_ddim(labels_tensor, num_inference_steps=ddim_steps)

            samples_np = (samples.cpu().numpy().transpose(0, 2, 3, 1) * 255.0).astype(np.uint8)

            for idx in range(current_batch):
                img_num = generated_for_grade + idx + 1
                img_id = f"synthetic_grade_{grade}_{img_num:04d}"
                filename = f"{img_id}.png"
                img_path = grade_dir / filename

                Image.fromarray(samples_np[idx]).save(img_path)

                metadata_records.append({
                    "id_code": img_id,
                    "diagnosis": grade,
                    "class_name": DR_CLASS_MAPPING[grade],
                    "is_synthetic": True,
                    "image_path": str(img_path.resolve()),
                    "resolution": f"{img_size}x{img_size}",
                    "ddim_steps": ddim_steps,
                    "random_seed": random_seed,
                })

            generated_for_grade += current_batch
            total_generated += current_batch

        logger.info(f"Completed Grade {grade}: {generated_for_grade} synthetic images created.")

    duration = time.time() - start_time
    logger.info(f"Generated a total of {total_generated} synthetic images in {duration:.1f}s.")

    # Save metadata
    meta_df = pd.DataFrame(metadata_records)
    meta_path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "generation_metadata.csv"
    meta_df.to_csv(meta_path, index=False)
    logger.info(f"Saved generation metadata to {meta_path}")

    return meta_df


if __name__ == "__main__":
    generate_synthetic_dataset()
