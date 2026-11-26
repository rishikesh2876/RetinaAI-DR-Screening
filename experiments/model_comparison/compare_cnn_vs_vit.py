"""Cross-Architecture Comparison: EfficientNet-B0 (CNN) vs ViT-Tiny (Vision Transformer).

Compares CNN and ViT across all four dataset strategies:
1. Original Dataset (N=2,562)
2. PCA-Reduced Dataset (N=2,516)
3. Random Undersampling (N=963)
4. Conditional DDPM-Balanced Dataset (N=6,315)

Generates comparison tables and publication-quality comparative dashboards.
"""

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger

logger = get_logger("CompareCNNvsViT")


def generate_cross_architecture_comparison():
    output_dir = PROJECT_ROOT / "outputs" / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    cnn_csv_path = PROJECT_ROOT / "outputs" / "class_imbalance" / "final_comparison" / "model_comparison.csv"
    vit_csv_path = PROJECT_ROOT / "outputs" / "vit" / "comparison" / "vit_comparison.csv"

    if not cnn_csv_path.exists():
        raise FileNotFoundError(f"CNN comparison CSV not found: {cnn_csv_path}")
    if not vit_csv_path.exists():
        raise FileNotFoundError(f"ViT comparison CSV not found: {vit_csv_path}")

    cnn_df = pd.read_csv(cnn_csv_path)
    vit_df = pd.read_csv(vit_csv_path)

    # Standardize dataset names
    dataset_order = [
        "Original Dataset",
        "PCA-Reduced",
        "Random Undersampling",
        "DDPM-Balanced",
    ]

    # Map CNN names
    cnn_map = {
        "Baseline CNN": "Original Dataset",
        "PCA Thresh 0.95": "PCA-Reduced",
        "PCA Thresh 0.90": "PCA-Reduced",
        "Random Undersampling": "Random Undersampling",
        "Conditional DDPM Balanced": "DDPM-Balanced",
    }

    # Map ViT names
    vit_map = {
        "ViT-Tiny Original": "Original Dataset",
        "ViT-Tiny PCA-Reduced": "PCA-Reduced",
        "ViT-Tiny Random Undersampling": "Random Undersampling",
        "ViT-Tiny DDPM-Balanced": "DDPM-Balanced",
    }

    cnn_rows = []
    for _, row in cnn_df.iterrows():
        m_name = row["Model"]
        if m_name in cnn_map:
            ds = cnn_map[m_name]
            # Avoid duplicate PCA rows
            if any(r["Dataset Approach"] == ds for r in cnn_rows):
                continue
            r_dict = row.to_dict()
            r_dict["Architecture"] = "EfficientNet-B0 (CNN)"
            r_dict["Dataset Approach"] = ds
            cnn_rows.append(r_dict)

    vit_rows = []
    for _, row in vit_df.iterrows():
        m_name = row["Model"]
        if m_name in vit_map:
            ds = vit_map[m_name]
            r_dict = row.to_dict()
            r_dict["Architecture"] = "ViT-Tiny (Transformer)"
            r_dict["Dataset Approach"] = ds
            vit_rows.append(r_dict)

    combined_df = pd.DataFrame(cnn_rows + vit_rows)
    # Reorder columns
    cols = ["Architecture", "Dataset Approach", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1", "QWK", "Grade 0 Recall", "Grade 1 Recall", "Grade 2 Recall", "Grade 3 Recall", "Grade 4 Recall"]
    cols = [c for c in cols if c in combined_df.columns]
    combined_df = combined_df[cols]

    comp_csv = output_dir / "cnn_vs_vit_comparison.csv"
    combined_df.to_csv(comp_csv, index=False)
    logger.info(f"Saved cross-architecture comparison to {comp_csv}")

    # Prepare plotting data aligned by dataset order
    cnn_sub = combined_df[combined_df["Architecture"] == "EfficientNet-B0 (CNN)"].set_index("Dataset Approach").reindex(dataset_order)
    vit_sub = combined_df[combined_df["Architecture"] == "ViT-Tiny (Transformer)"].set_index("Dataset Approach").reindex(dataset_order)

    # 1. Multi-Metric 4-Panel Comprehensive Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
    x = np.arange(len(dataset_order))
    w = 0.35

    metrics_config = [
        ("Accuracy", "Validation Accuracy", axes[0, 0], (0.65, 0.90)),
        ("Macro F1", "Macro F1-Score", axes[0, 1], (0.50, 0.80)),
        ("QWK", "Quadratic Weighted Kappa (QWK)", axes[1, 0], (0.75, 0.95)),
        ("Grade 4 Recall", "Grade 4 (Proliferative DR) Recall", axes[1, 1], (0.20, 0.70)),
    ]

    for col, title, ax, ylim in metrics_config:
        bars_cnn = ax.bar(x - w/2, cnn_sub[col], w, label="EfficientNet-B0", color="#1f77b4", edgecolor="black", linewidth=0.5)
        bars_vit = ax.bar(x + w/2, vit_sub[col], w, label="ViT-Tiny", color="#2ca02c", edgecolor="black", linewidth=0.5)

        ax.set_ylabel("Score", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(dataset_order, rotation=15, ha="right", fontsize=9)
        ax.set_ylim(ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)

        # Value annotations
        for b in bars_cnn:
            val = b.get_height()
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width()/2, val + 0.005, f"{val:.3f}", ha="center", fontsize=7, color="#1f77b4", fontweight="bold")
        for b in bars_vit:
            val = b.get_height()
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width()/2, val + 0.005, f"{val:.3f}", ha="center", fontsize=7, color="#2ca02c", fontweight="bold")

    plt.suptitle("RetinaAI Architecture Benchmark: EfficientNet-B0 vs ViT-Tiny Across 4 Dataset Strategies", fontsize=13, fontweight="bold")
    plt.tight_layout()
    dashboard_path = output_dir / "cnn_vs_vit_comprehensive_dashboard.png"
    plt.savefig(dashboard_path)
    plt.close()
    logger.info(f"Saved comprehensive dashboard to {dashboard_path}")

    # 2. Individual Metric Comparison Figures
    for col, title, _, ylim in metrics_config:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
        bars_cnn = ax.bar(x - w/2, cnn_sub[col], w, label="EfficientNet-B0 (CNN)", color="#1f77b4")
        bars_vit = ax.bar(x + w/2, vit_sub[col], w, label="ViT-Tiny (Transformer)", color="#2ca02c")

        ax.set_ylabel("Score", fontsize=10, fontweight="bold")
        ax.set_title(f"{title}: CNN vs ViT Across Datasets", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(dataset_order, fontsize=9)
        ax.set_ylim(ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()

        for b in bars_cnn:
            val = b.get_height()
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width()/2, val + 0.005, f"{val:.3f}", ha="center", fontsize=7.5)
        for b in bars_vit:
            val = b.get_height()
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width()/2, val + 0.005, f"{val:.3f}", ha="center", fontsize=7.5)

        safe_col = col.lower().replace(" ", "_")
        plt.tight_layout()
        plt.savefig(output_dir / f"cnn_vs_vit_{safe_col}_comparison.png")
        plt.close()

    print("\n=== Final Cross-Architecture Comparison Table ===")
    print(combined_df.to_string(index=False))


if __name__ == "__main__":
    generate_cross_architecture_comparison()
