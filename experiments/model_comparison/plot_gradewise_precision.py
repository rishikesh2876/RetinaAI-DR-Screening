"""
Precision Visualization Script for RetinaAI.
Generates comparative grade-wise precision graphs for:
1. CNN (EfficientNet-B0) across 4 dataset approaches
2. ViT-Tiny across 4 dataset approaches
3. Combined CNN vs ViT cross-architecture comparison across all 8 configurations

All values are read strictly from existing JSON metrics without retraining or modification.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Base paths
PROJECT_ROOT = Path("D:/Academics/DL/RetinaAI_DR_Screening")
CNN_JSON_PATH = PROJECT_ROOT / "outputs/class_imbalance/final_comparison/detailed_model_metrics.json"
VIT_JSON_PATH = PROJECT_ROOT / "outputs/vit/comparison/detailed_vit_metrics.json"

OUT_CNN = PROJECT_ROOT / "outputs/class_imbalance/final_comparison/gradewise_precision_comparison.png"
OUT_VIT = PROJECT_ROOT / "outputs/vit/comparison/vit_gradewise_precision.png"
OUT_COMBINED = PROJECT_ROOT / "outputs/model_comparison/cnn_vs_vit_precision_comparison.png"

# Grade definitions
CLASS_KEYS = [
    "class_0_No DR",
    "class_1_Mild",
    "class_2_Moderate",
    "class_3_Severe",
    "class_4_Proliferative DR",
]
GRADE_LABELS = [
    "Grade 0\n(No DR)",
    "Grade 1\n(Mild)",
    "Grade 2\n(Moderate)",
    "Grade 3\n(Severe)",
    "Grade 4\n(Proliferative)",
]

# Set styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def load_metrics():
    with open(CNN_JSON_PATH, "r") as f:
        cnn_data = json.load(f)
    with open(VIT_JSON_PATH, "r") as f:
        vit_data = json.load(f)
    return cnn_data, vit_data


def plot_cnn_precision(cnn_data):
    """Plot 1: CNN Comparative Grade-wise Precision"""
    approaches = [
        ("Original Dataset", "Baseline CNN", "#1f77b4"),
        ("PCA-Reduced", "PCA Thresh 0.95", "#ff7f0e"),
        ("Random Undersampling", "Random Undersampling", "#d62728"),
        ("DDPM-Balanced", "Conditional DDPM Balanced", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    x = np.arange(len(GRADE_LABELS))
    w = 0.18
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for idx, (label, model_key, color) in enumerate(approaches):
        metrics = cnn_data[model_key]["classwise_metrics"]
        precisions = [metrics[c]["precision"] for c in CLASS_KEYS]
        bars = ax.bar(
            x + offsets[idx],
            precisions,
            w,
            label=f"CNN {label}",
            color=color,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.9,
        )
        # Value annotations
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="semibold",
            )

    ax.set_ylabel("Precision Score", fontsize=11, fontweight="bold")
    ax.set_title("CNN (EfficientNet-B0) Grade-wise Precision Across Dataset Approaches", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(GRADE_LABELS, fontsize=9.5, fontweight="medium")
    ax.set_ylim(0, 1.12)
    ax.legend(title="Training Dataset Approach", loc="upper right", frameon=True, framealpha=0.95, fontsize=9, title_fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    OUT_CNN.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_CNN)
    plt.close()
    print(f"Saved: {OUT_CNN}")


def plot_vit_precision(vit_data):
    """Plot 2: ViT Comparative Grade-wise Precision"""
    approaches = [
        ("Original Dataset", "ViT-Tiny Original", "#1f77b4"),
        ("PCA-Reduced", "ViT-Tiny PCA-Reduced", "#ff7f0e"),
        ("Random Undersampling", "ViT-Tiny Random Undersampling", "#d62728"),
        ("DDPM-Balanced", "ViT-Tiny DDPM-Balanced", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    x = np.arange(len(GRADE_LABELS))
    w = 0.18
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for idx, (label, model_key, color) in enumerate(approaches):
        metrics = vit_data[model_key]["classwise_metrics"]
        precisions = [metrics[c]["precision"] for c in CLASS_KEYS]
        bars = ax.bar(
            x + offsets[idx],
            precisions,
            w,
            label=f"ViT {label}",
            color=color,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.9,
        )
        # Value annotations
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="semibold",
            )

    ax.set_ylabel("Precision Score", fontsize=11, fontweight="bold")
    ax.set_title("ViT-Tiny Grade-wise Precision Across Dataset Approaches", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(GRADE_LABELS, fontsize=9.5, fontweight="medium")
    ax.set_ylim(0, 1.12)
    ax.legend(title="Training Dataset Approach", loc="upper right", frameon=True, framealpha=0.95, fontsize=9, title_fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    OUT_VIT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_VIT)
    plt.close()
    print(f"Saved: {OUT_VIT}")


def plot_combined_precision(cnn_data, vit_data):
    """Plot 3: Combined CNN vs ViT Grade-wise Precision (All 8 Configurations)"""
    configurations = [
        # Dataset Approach, CNN Key, ViT Key, Base Color
        ("Original Dataset", "Baseline CNN", "ViT-Tiny Original", "#1f77b4"),
        ("PCA-Reduced", "PCA Thresh 0.95", "ViT-Tiny PCA-Reduced", "#ff7f0e"),
        ("Random Undersampling", "Random Undersampling", "ViT-Tiny Random Undersampling", "#d62728"),
        ("DDPM-Balanced", "Conditional DDPM Balanced", "ViT-Tiny DDPM-Balanced", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=300)
    x = np.arange(len(GRADE_LABELS))

    # Total 8 bars per grade: 4 approaches x 2 architectures
    w = 0.095
    offsets = np.linspace(-3.5 * w, 3.5 * w, 8)

    config_idx = 0
    for app_name, cnn_key, vit_key, base_color in configurations:
        # CNN Bar (Solid)
        cnn_prec = [cnn_data[cnn_key]["classwise_metrics"][c]["precision"] for c in CLASS_KEYS]
        bars_cnn = ax.bar(
            x + offsets[config_idx],
            cnn_prec,
            w,
            label=f"CNN – {app_name}",
            color=base_color,
            edgecolor="black",
            linewidth=0.5,
            alpha=0.9,
        )
        config_idx += 1

        # ViT Bar (Hatched with same color)
        vit_prec = [vit_data[vit_key]["classwise_metrics"][c]["precision"] for c in CLASS_KEYS]
        bars_vit = ax.bar(
            x + offsets[config_idx],
            vit_prec,
            w,
            label=f"ViT – {app_name}",
            color=base_color,
            edgecolor="black",
            hatch="//",
            linewidth=0.5,
            alpha=0.65,
        )
        config_idx += 1

    ax.set_ylabel("Precision Score", fontsize=11, fontweight="bold")
    ax.set_title("Cross-Architecture Grade-wise Precision: EfficientNet-B0 vs. ViT-Tiny (All 8 Configurations)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(GRADE_LABELS, fontsize=10, fontweight="medium")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    # Clean two-column legend
    ax.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.5,
        title="Architecture & Dataset Approach (Solid = CNN, Hatched = ViT)",
        title_fontsize=9.5,
    )

    plt.tight_layout()
    OUT_COMBINED.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_COMBINED)
    plt.close()
    print(f"Saved: {OUT_COMBINED}")


if __name__ == "__main__":
    cnn_data, vit_data = load_metrics()
    plot_cnn_precision(cnn_data)
    plot_vit_precision(vit_data)
    plot_combined_precision(cnn_data, vit_data)
    print("All three precision comparison visualizations successfully generated.")
