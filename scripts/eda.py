"""Exploratory Data Analysis (EDA) and Dataset Validation for RetinaAI.

Validates the APTOS 2019 dataset, calculates descriptive statistics,
analyzes image dimension distributions, and generates visual artifacts.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from tqdm import tqdm

from src.preprocessing.dataset_validator import DatasetValidator
from src.utils.constants import DR_CLASS_MAPPING, DR_CLASS_NAMES
from src.utils.logger import get_logger

logger = get_logger("EDA")


def run_eda(
    raw_csv_path: Path = Path("data/raw/train.csv"),
    raw_image_dir: Path = Path("data/raw/train_images"),
    output_dir: Path = Path("outputs/eda"),
) -> None:
    """Executes full exploratory data analysis and generates summary reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 60)
    logger.info("Starting RetinaAI Dataset Validation & EDA Pipeline")
    logger.info("=" * 60)

    # 1. Dataset Validation
    validator = DatasetValidator(csv_path=raw_csv_path, image_dir=raw_image_dir)
    validation_report = validator.validate()
    validator.save_report(validation_report, output_dir / "validation_report.json")

    # 2. Tabular dataset statistics
    df = pd.read_csv(raw_csv_path)
    total_images = len(df)
    unique_ids = int(df["id_code"].nunique())
    missing_values = int(df.isnull().sum().sum())
    duplicate_records = int(df.duplicated(subset=["id_code"]).sum())

    logger.info(f"Total labelled records: {total_images}")
    logger.info(f"Unique image IDs: {unique_ids}")
    logger.info(f"Duplicate records: {duplicate_records}")
    logger.info(f"Missing values: {missing_values}")

    # Class distribution
    class_counts = df["diagnosis"].value_counts().sort_index()
    class_dist_data = []
    for grade in range(5):
        count = int(class_counts.get(grade, 0))
        pct = (count / total_images) * 100 if total_images > 0 else 0.0
        class_dist_data.append({
            "diagnosis": grade,
            "class_name": DR_CLASS_MAPPING[grade],
            "count": count,
            "percentage": round(pct, 2),
        })

    df_class_dist = pd.DataFrame(class_dist_data)
    class_dist_csv = output_dir / "class_distribution.csv"
    df_class_dist.to_csv(class_dist_csv, index=False)
    logger.info(f"Class distribution saved to {class_dist_csv}")

    # 3. Class distribution visualization
    plt.figure(figsize=(9, 5.5), dpi=300)
    palette = ["#2b5c8f", "#3e8e7e", "#e2a03f", "#d95f02", "#b30000"]
    bars = plt.bar(
        df_class_dist["class_name"],
        df_class_dist["count"],
        color=palette,
        edgecolor="black",
        linewidth=0.8,
        width=0.6,
    )

    for bar, pct in zip(bars, df_class_dist["percentage"]):
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + max(total_images * 0.015, 10),
            f"{int(yval)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.title("APTOS 2019 Blindness Detection: DR Severity Distribution", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Diabetic Retinopathy Grade", fontsize=11, fontweight="semibold")
    plt.ylabel("Number of Retinal Images", fontsize=11, fontweight="semibold")
    plt.ylim(0, max(df_class_dist["count"]) * 1.18)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    class_dist_plot = output_dir / "class_distribution.png"
    plt.savefig(class_dist_plot, dpi=300)
    plt.close()
    logger.info(f"Class distribution plot saved to {class_dist_plot}")

    # 4. Image Dimensions and Formats Survey
    logger.info("Surveying image dimensions and aspect ratios across dataset...")
    dimensions_data = []
    format_counts: Dict[str, int] = {}
    corrupt_count = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Analyzing images"):
        img_id = str(row["id_code"])
        img_file = raw_image_dir / f"{img_id}.png"
        if not img_file.exists():
            continue

        try:
            with Image.open(img_file) as img:
                w, h = img.size
                fmt = img.format or "PNG"
                format_counts[fmt] = format_counts.get(fmt, 0) + 1
                aspect_ratio = round(w / h, 4) if h > 0 else 0.0
                dimensions_data.append({
                    "id_code": img_id,
                    "diagnosis": int(row["diagnosis"]),
                    "class_name": DR_CLASS_MAPPING[int(row["diagnosis"])],
                    "width": w,
                    "height": h,
                    "aspect_ratio": aspect_ratio,
                    "format": fmt,
                })
        except Exception as e:
            corrupt_count += 1
            logger.warning(f"Error reading image {img_file.name}: {e}")

    df_dims = pd.DataFrame(dimensions_data)
    dims_csv = output_dir / "image_dimensions.csv"
    df_dims.to_csv(dims_csv, index=False)
    logger.info(f"Image dimensions dataset saved to {dims_csv}")

    # 5. Image Dimension and Aspect Ratio Distribution Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # Resolution scatter/hexbin or width vs height
    sns.scatterplot(
        data=df_dims,
        x="width",
        y="height",
        hue="class_name",
        palette=palette,
        alpha=0.6,
        s=30,
        ax=axes[0],
    )
    axes[0].set_title("Retinal Image Resolutions (Width vs Height)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Width (pixels)", fontsize=10)
    axes[0].set_ylabel("Height (pixels)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Aspect ratio histogram
    sns.histplot(
        df_dims["aspect_ratio"],
        bins=30,
        color="#2b5c8f",
        edgecolor="black",
        kde=True,
        ax=axes[1],
    )
    axes[1].set_title("Aspect Ratio Distribution (Width / Height)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Aspect Ratio", fontsize=10)
    axes[1].set_ylabel("Frequency", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    dims_plot = output_dir / "image_dimension_distribution.png"
    plt.savefig(dims_plot, dpi=300)
    plt.close()
    logger.info(f"Image dimensions plot saved to {dims_plot}")

    # 6. Representative Sample Grid (One per DR Grade)
    logger.info("Generating representative sample image grid across all 5 DR grades...")
    fig, axes = plt.subplots(1, 5, figsize=(16, 4), dpi=300)
    for grade in range(5):
        sample_rows = df[df["diagnosis"] == grade]
        if not sample_rows.empty:
            sample_id = sample_rows.iloc[0]["id_code"]
            img_path = raw_image_dir / f"{sample_id}.png"
            if img_path.exists():
                with Image.open(img_path) as img:
                    axes[grade].imshow(img)
                    axes[grade].set_title(
                        f"Grade {grade}: {DR_CLASS_MAPPING[grade]}\nID: {sample_id[:8]}...\n({img.width}x{img.height})",
                        fontsize=9,
                        fontweight="bold",
                    )
            else:
                axes[grade].text(0.5, 0.5, "Image Missing", ha="center", va="center")
        axes[grade].axis("off")

    plt.suptitle("APTOS 2019 Blindness Detection: Sample Fundus Images by Severity Grade", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    samples_plot = output_dir / "sample_images.png"
    plt.savefig(samples_plot, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Sample images plot saved to {samples_plot}")

    # 7. Generate EDA Summary Markdown Report
    summary_md = output_dir / "eda_summary.md"
    min_w, max_w = int(df_dims["width"].min()), int(df_dims["width"].max())
    min_h, max_h = int(df_dims["height"].min()), int(df_dims["height"].max())
    mean_w, mean_h = round(float(df_dims["width"].mean()), 1), round(float(df_dims["height"].mean()), 1)
    mean_aspect = round(float(df_dims["aspect_ratio"].mean()), 3)

    summary_content = f"""# Exploratory Data Analysis (EDA) Summary Report: RetinaAI

**Dataset:** APTOS 2019 Blindness Detection (Labelled Training Set)  
**Date Generated:** Real runtime execution output  
**Validation Status:** {"PASSED (0 critical errors)" if validation_report["validation_passed"] else "Completed with warnings"}

---

## 1. Dataset Overview

- **Total Labelled Images:** {total_images}
- **Unique Image Identifiers:** {unique_ids}
- **Duplicate Records:** {duplicate_records}
- **Missing Label Values:** {missing_values}
- **Corrupted / Unreadable Images:** {corrupt_count}
- **Image File Format:** {', '.join(f'{k} ({v})' for k, v in format_counts.items())}

---

## 2. Diabetic Retinopathy Class Distribution

| Grade | Clinical Severity | Image Count | Percentage |
| :---: | :--- | :---: | :---: |
"""
    for _, row in df_class_dist.iterrows():
        summary_content += f"| {int(row['diagnosis'])} | {row['class_name']} | {int(row['count'])} | {row['percentage']:.2f}% |\n"

    summary_content += f"""
**Key Clinical Finding:** The dataset exhibits substantial class imbalance. Grade 0 (No DR) constitutes {df_class_dist.loc[df_class_dist['diagnosis']==0, 'percentage'].values[0]:.1f}% of the total volume, while Grade 3 (Severe DR) accounts for only {df_class_dist.loc[df_class_dist['diagnosis']==3, 'percentage'].values[0]:.1f}%. Stratified sampling and class-weighted loss functions will be essential during model training to avoid majority-class bias.

---

## 3. Image Dimensions & Aspect Ratio Analysis

- **Width Range:** {min_w} px to {max_w} px (Mean: {mean_w} px)
- **Height Range:** {min_h} px to {max_h} px (Mean: {mean_h} px)
- **Mean Aspect Ratio (W/H):** {mean_aspect}
- **Aspect Ratio Range:** {df_dims['aspect_ratio'].min():.3f} to {df_dims['aspect_ratio'].max():.3f}

**Observations:**
1. Raw images originate from multiple camera systems and resolutions (e.g., 1050x700, 2416x1488, 3216x2136, 4288x2848).
2. Large unilluminated black margins exist on horizontal perimeters.
3. Standardized circular/dark-border cropping and bicubic/Lanczos resizing to 224x224 are required to homogenize inputs for CNN and Vision Transformer backbones.

---

## 4. Visual Artifacts Generated

1. `outputs/eda/class_distribution.png`: Bar chart displaying class frequencies and percentages.
2. `outputs/eda/class_distribution.csv`: Machine-readable class statistics.
3. `outputs/eda/image_dimensions.csv`: Per-image resolution and aspect ratio database.
4. `outputs/eda/image_dimension_distribution.png`: Scatter plot and aspect ratio histogram.
5. `outputs/eda/sample_images.png`: 5-class visual clinical comparison grid.
6. `outputs/eda/validation_report.json`: JSON output of all schema, decode, and file integrity checks.
"""

    summary_md.write_text(summary_content, encoding="utf-8")
    logger.info(f"EDA Summary Markdown report written to {summary_md}")
    logger.info("EDA Pipeline completed successfully.")


if __name__ == "__main__":
    run_eda()
