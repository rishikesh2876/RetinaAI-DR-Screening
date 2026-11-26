"""Comprehensive Comparison Script for RetinaAI Class Imbalance Experiments.

Evaluates 6 models on the untouched validation set (data/splits/validation.csv, N=550):
1. Baseline CNN (checkpoints/cnn/best_model.pth)
2. Conditional DDPM Balanced CNN (checkpoints/class_imbalance/gan_diffusion/best_model.pth)
3. PCA Threshold 0.90 CNN (checkpoints/class_imbalance/pca/thresh_0.90/best_model.pth)
4. PCA Threshold 0.95 CNN (checkpoints/class_imbalance/pca/thresh_0.95/best_model.pth)
5. PCA Threshold 0.98 CNN (checkpoints/class_imbalance/pca/thresh_0.98/best_model.pth)
6. Random Undersampling CNN (checkpoints/class_imbalance/undersampling/best_model.pth)

Generates comparison tables (CSV), multi-panel figures (PNG), confusion matrices,
dataset distribution charts, and PCA reduction charts.
"""

from pathlib import Path
import sys
import json
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.metrics import compute_classification_metrics
from src.models.model_loader import load_trained_cnn
from src.models.model_utils import RetinaDataset, get_validation_transforms
from src.utils.constants import DR_CLASS_MAPPING, DR_CLASS_NAMES, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("CompareApproaches")


def evaluate_model_on_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets, _ in val_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    metrics = compute_classification_metrics(y_true, y_pred)
    return metrics, y_true, y_pred


def run_comparative_evaluation():
    output_dir = PROJECT_ROOT / "outputs" / "class_imbalance" / "final_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    val_csv = PROJECT_ROOT / "data" / "splits" / "validation.csv"
    val_img_dir = PROJECT_ROOT / "data" / "processed" / "validation"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_dataset = RetinaDataset(
        df_or_csv=val_csv,
        img_dir=val_img_dir,
        transform=get_validation_transforms(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    models_to_evaluate = [
        ("Baseline CNN", PROJECT_ROOT / "checkpoints" / "cnn" / "best_model.pth"),
        ("Conditional DDPM Balanced", PROJECT_ROOT / "checkpoints" / "class_imbalance" / "gan_diffusion" / "best_model.pth"),
        ("PCA Thresh 0.90", PROJECT_ROOT / "checkpoints" / "class_imbalance" / "pca" / "thresh_0.90" / "best_model.pth"),
        ("PCA Thresh 0.95", PROJECT_ROOT / "checkpoints" / "class_imbalance" / "pca" / "thresh_0.95" / "best_model.pth"),
        ("PCA Thresh 0.98", PROJECT_ROOT / "checkpoints" / "class_imbalance" / "pca" / "thresh_0.98" / "best_model.pth"),
        ("Random Undersampling", PROJECT_ROOT / "checkpoints" / "class_imbalance" / "undersampling" / "best_model.pth"),
    ]

    results_table = []
    full_metrics_records = {}

    for name, ckpt_path in models_to_evaluate:
        if not ckpt_path.exists():
            logger.warning(f"Checkpoint not found for {name}: {ckpt_path}. Skipping.")
            continue

        logger.info(f"Evaluating {name} from {ckpt_path.name}...")
        model = load_trained_cnn(ckpt_path, device=device)
        metrics, y_true, y_pred = evaluate_model_on_val(model, val_loader, device=device)

        full_metrics_records[name] = metrics

        # Extract per-class recall
        cm_metrics = metrics["classwise_metrics"]
        g0_rec = cm_metrics["class_0_No DR"]["recall"]
        g1_rec = cm_metrics["class_1_Mild"]["recall"]
        g2_rec = cm_metrics["class_2_Moderate"]["recall"]
        g3_rec = cm_metrics["class_3_Severe"]["recall"]
        g4_rec = cm_metrics["class_4_Proliferative DR"]["recall"]

        results_table.append({
            "Model": name,
            "Accuracy": metrics["accuracy"],
            "Macro Precision": metrics["macro_precision"],
            "Macro Recall": metrics["macro_recall"],
            "Macro F1": metrics["macro_f1"],
            "Weighted F1": metrics["weighted_f1"],
            "QWK": metrics["quadratic_weighted_kappa"],
            "Grade 0 Recall": g0_rec,
            "Grade 1 Recall": g1_rec,
            "Grade 2 Recall": g2_rec,
            "Grade 3 Recall": g3_rec,
            "Grade 4 Recall": g4_rec,
        })

        # Plot individual confusion matrix
        safe_name = name.lower().replace(" ", "_")
        cm_path = output_dir / f"confusion_matrix_{safe_name}.png"
        plot_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            class_names=DR_CLASS_NAMES,
            output_path=cm_path,
            title=f"Confusion Matrix – {name}",
            normalize=True,
        )

    comp_df = pd.DataFrame(results_table)
    comp_csv_path = output_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    logger.info(f"Saved model comparison table to {comp_csv_path}")

    # Save detailed JSON metrics
    with open(output_dir / "detailed_model_metrics.json", "w") as f:
        json.dump(full_metrics_records, f, indent=2)

    # 1. Overall Model Comparison Chart (Accuracy, Macro F1, QWK)
    if not comp_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        x = np.arange(len(comp_df))
        width = 0.25

        ax.bar(x - width, comp_df["Accuracy"], width, label="Accuracy", color="#1f77b4")
        ax.bar(x, comp_df["Macro F1"], width, label="Macro F1", color="#2ca02c")
        ax.bar(x + width, comp_df["QWK"], width, label="QWK", color="#ff7f0e")

        ax.set_ylabel("Score", fontsize=11, fontweight="bold")
        ax.set_title("Overall Model Comparison Across Class-Imbalance Approaches", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["Model"], rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for i in range(len(comp_df)):
            ax.text(x[i] - width, comp_df["Accuracy"].iloc[i] + 0.02, f"{comp_df['Accuracy'].iloc[i]:.2f}", ha="center", fontsize=7)
            ax.text(x[i], comp_df["Macro F1"].iloc[i] + 0.02, f"{comp_df['Macro F1'].iloc[i]:.2f}", ha="center", fontsize=7)
            ax.text(x[i] + width, comp_df["QWK"].iloc[i] + 0.02, f"{comp_df['QWK'].iloc[i]:.2f}", ha="center", fontsize=7)

        plt.tight_layout()
        plt.savefig(output_dir / "overall_model_comparison.png")
        plt.close()

        # 2. Grade-wise Recall Comparison Chart
        recall_cols = ["Grade 0 Recall", "Grade 1 Recall", "Grade 2 Recall", "Grade 3 Recall", "Grade 4 Recall"]
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
        x = np.arange(len(comp_df))
        n_grades = len(recall_cols)
        w = 0.15
        offsets = np.linspace(-w * 2, w * 2, n_grades)
        colors = ["#3274a1", "#e1812c", "#3a923a", "#c03d3e", "#9672ac"]

        for idx, col in enumerate(recall_cols):
            ax.bar(x + offsets[idx], comp_df[col], w, label=col.replace(" Recall", ""), color=colors[idx])

        ax.set_ylabel("Recall Score", fontsize=11, fontweight="bold")
        ax.set_title("Grade-wise Recall Comparison (Impact on Minority Classes)", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["Model"], rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.legend(title="DR Grade", loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_dir / "gradewise_recall_comparison.png")
        plt.close()

        # 3. Grade-wise F1 Comparison Chart
        f1_data = []
        for model_name, m_dict in full_metrics_records.items():
            cm = m_dict["classwise_metrics"]
            f1_data.append({
                "Model": model_name,
                "Grade 0": cm["class_0_No DR"]["f1_score"],
                "Grade 1": cm["class_1_Mild"]["f1_score"],
                "Grade 2": cm["class_2_Moderate"]["f1_score"],
                "Grade 3": cm["class_3_Severe"]["f1_score"],
                "Grade 4": cm["class_4_Proliferative DR"]["f1_score"],
            })
        f1_df = pd.DataFrame(f1_data)
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
        x = np.arange(len(f1_df))
        grade_labels = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]
        for idx, g in enumerate(grade_labels):
            ax.bar(x + offsets[idx], f1_df[g], w, label=g, color=colors[idx])
        ax.set_ylabel("F1 Score", fontsize=11, fontweight="bold")
        ax.set_title("Grade-wise F1-Score Comparison Across Models", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(f1_df["Model"], rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.legend(title="DR Grade", loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_dir / "gradewise_f1_comparison.png")
        plt.close()

    # 4. Dataset Distribution Comparison Chart
    train_orig = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "train.csv")
    orig_counts = train_orig["diagnosis"].value_counts().sort_index().tolist()

    under_csv = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "undersampling" / "balanced_train.csv"
    under_counts = pd.read_csv(under_csv)["diagnosis"].value_counts().sort_index().tolist() if under_csv.exists() else [0]*5

    pca_csv = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "pca" / "preserved_images_thresh_0.95.csv"
    pca_counts = pd.read_csv(pca_csv)["diagnosis"].value_counts().sort_index().tolist() if pca_csv.exists() else [0]*5

    ddpm_csv = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "balanced_train.csv"
    ddpm_counts = pd.read_csv(ddpm_csv)["diagnosis"].value_counts().sort_index().tolist() if ddpm_csv.exists() else [0]*5

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    x = np.arange(5)
    w = 0.2
    ax.bar(x - 1.5 * w, orig_counts, w, label="Original Training (N=2,562)", color="#7f7f7f")
    ax.bar(x - 0.5 * w, under_counts, w, label=f"Undersampled (N={sum(under_counts)})", color="#d62728")
    ax.bar(x + 0.5 * w, pca_counts, w, label=f"PCA 0.95 Preserved (N={sum(pca_counts)})", color="#ff7f0e")
    ax.bar(x + 1.5 * w, ddpm_counts, w, label=f"DDPM Balanced (N={sum(ddpm_counts)})", color="#2ca02c")

    ax.set_xlabel("Diabetic Retinopathy Grade", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Training Images", fontsize=11, fontweight="bold")
    ax.set_title("Training Set Distribution Across Class-Imbalance Approaches", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Gr {c}\n{DR_CLASS_MAPPING[c]}" for c in range(5)], fontsize=9)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "dataset_distribution_comparison.png")
    plt.close()

    # 5. PCA Preservation/Removal Comparison Chart
    pca_summary_file = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "pca" / "pca_image_count_summary.csv"
    if pca_summary_file.exists():
        pca_summary = pd.read_csv(pca_summary_file)
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        x_pca = np.arange(len(pca_summary))
        wp = 0.35
        ax.bar(x_pca - wp/2, pca_summary["preserved_image_count"], wp, label="Preserved Images", color="#2ca02c")
        ax.bar(x_pca + wp/2, pca_summary["removed_image_count"], wp, label="Removed Images", color="#d62728")
        ax.set_xticks(x_pca)
        ax.set_xticklabels([f"Thresh {t}" for t in pca_summary["threshold"]], fontsize=10)
        ax.set_ylabel("Image Count", fontsize=11, fontweight="bold")
        ax.set_title("PCA Similarity Image Preservation vs Removal by Threshold", fontsize=11, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for i in range(len(pca_summary)):
            ax.text(x_pca[i] - wp/2, pca_summary["preserved_image_count"].iloc[i] + 30, str(pca_summary["preserved_image_count"].iloc[i]), ha="center", fontsize=8)
            ax.text(x_pca[i] + wp/2, pca_summary["removed_image_count"].iloc[i] + 30, str(pca_summary["removed_image_count"].iloc[i]), ha="center", fontsize=8)

        plt.tight_layout()
        plt.savefig(output_dir / "pca_preservation_removal_comparison.png")
        plt.close()

    print("\n=== Final Model Comparison Table ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    run_comparative_evaluation()
