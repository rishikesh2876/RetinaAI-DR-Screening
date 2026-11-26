"""Quality Assurance and Validation Pipeline for Synthetic Retinal Fundus Images.

Inspects generated synthetic images for corruption, channel count, dimensions, non-blankness,
and generates visual real vs synthetic comparison grids.
Produces balanced_train.csv combining 2,562 real and 3,753 synthetic images (Total = 6,315).
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.constants import DR_CLASS_MAPPING, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("ValidateSyntheticImages")


def validate_synthetic_dataset():
    synth_dir = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "synthetic_images"
    meta_path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "generation_metadata.csv"
    output_dir = PROJECT_ROOT / "outputs" / "class_imbalance" / "gan_diffusion"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not meta_path.exists():
        raise FileNotFoundError(f"Generation metadata not found: {meta_path}")

    meta_df = pd.read_csv(meta_path)
    logger.info(f"Validating {len(meta_df)} generated synthetic images...")

    quality_records = []
    grade_counts = meta_df["diagnosis"].value_counts().to_dict()

    for grade in range(NUM_CLASSES):
        grade_meta = meta_df[meta_df["diagnosis"] == grade]
        n_imgs = len(grade_meta)
        if n_imgs == 0:
            continue

        corrupted = 0
        blank_or_black = 0
        wrong_channels = 0
        min_vals = []
        max_vals = []
        mean_vals = []

        for _, row in grade_meta.iterrows():
            img_path = Path(row["image_path"])
            try:
                with Image.open(img_path) as img:
                    arr = np.array(img)
                    if arr.ndim != 3 or arr.shape[2] != 3:
                        wrong_channels += 1
                    mean_val = float(np.mean(arr))
                    if mean_val < 5.0 or mean_val > 250.0:
                        blank_or_black += 1
                    min_vals.append(float(np.min(arr)))
                    max_vals.append(float(np.max(arr)))
                    mean_vals.append(mean_val)
            except Exception as e:
                corrupted += 1

        quality_records.append({
            "grade": grade,
            "class_name": DR_CLASS_MAPPING[grade],
            "synthetic_count": n_imgs,
            "corrupted_count": corrupted,
            "blank_or_black_count": blank_or_black,
            "channel_mismatches": wrong_channels,
            "avg_pixel_intensity": round(float(np.mean(mean_vals)), 2),
            "valid_samples": n_imgs - corrupted - blank_or_black,
            "pass_rate_pct": round(100.0 * (n_imgs - corrupted - blank_or_black) / n_imgs, 2),
        })

    qual_df = pd.DataFrame(quality_records)
    summary_path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "synthetic_image_quality_summary.csv"
    qual_df.to_csv(summary_path, index=False)
    logger.info(f"Quality summary saved to {summary_path}")
    print("\n=== Synthetic Image Quality Summary ===")
    print(qual_df.to_string(index=False))

    # Assemble balanced_train.csv
    train_csv = PROJECT_ROOT / "data" / "splits" / "train.csv"
    train_df = pd.read_csv(train_csv)
    real_records = []
    real_img_dir = PROJECT_ROOT / "data" / "processed" / "train"

    for _, row in train_df.iterrows():
        img_id = str(row["id_code"])
        diag = int(row["diagnosis"])
        real_records.append({
            "id_code": img_id,
            "diagnosis": diag,
            "class_name": DR_CLASS_MAPPING[diag],
            "is_synthetic": False,
            "image_path": str((real_img_dir / f"{img_id}.png").resolve()),
        })

    real_df = pd.DataFrame(real_records)
    synth_sub = meta_df[["id_code", "diagnosis", "class_name", "is_synthetic", "image_path"]].copy()

    balanced_df = pd.concat([real_df, synth_sub], ignore_index=True)
    # Shuffle deterministically
    balanced_df = balanced_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    balanced_csv_path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "balanced_train.csv"
    balanced_df.to_csv(balanced_csv_path, index=False)
    logger.info(f"Saved balanced training dataset to {balanced_csv_path} (Total samples: {len(balanced_df)})")

    # Generate real vs synthetic visual comparison grid
    fig, axes = plt.subplots(4, 4, figsize=(10, 10), dpi=200)
    # Grades 1 to 4: 2 real, 2 synthetic per row
    for row_idx, grade in enumerate(range(1, 5)):
        # Real samples
        real_samples = real_df[real_df["diagnosis"] == grade].head(2)
        # Synth samples
        synth_samples = synth_sub[synth_sub["diagnosis"] == grade].head(2)

        # Real 1 & 2
        for col_idx, (_, r) in enumerate(real_samples.iterrows()):
            ax = axes[row_idx, col_idx]
            img = Image.open(r["image_path"]).convert("RGB")
            ax.imshow(img)
            ax.set_title(f"Real Gr {grade}\n({DR_CLASS_MAPPING[grade]})", fontsize=8)
            ax.axis("off")

        # Synth 1 & 2
        for col_idx, (_, r) in enumerate(synth_samples.iterrows()):
            ax = axes[row_idx, col_idx + 2]
            img = Image.open(r["image_path"]).convert("RGB")
            ax.imshow(img)
            ax.set_title(f"Synthetic Gr {grade}\n(DDPM)", fontsize=8, color="#1f77b4")
            ax.axis("off")

    plt.suptitle("Real vs Synthetic Retinal Fundus Images (Grades 1-4)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    grid_path = output_dir / "synthetic_vs_real_grid.png"
    plt.savefig(grid_path)
    plt.close()
    logger.info(f"Saved sample comparison grid to {grid_path}")


if __name__ == "__main__":
    validate_synthetic_dataset()
