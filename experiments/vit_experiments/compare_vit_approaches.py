"""Comparative Evaluation Suite for all Four ViT-Tiny Experimental Models.

Evaluates the four trained ViT-Tiny models on the untouched validation set (N=550):
1. ViT-Tiny Original Dataset (checkpoints/vit/original/best_model.pth)
2. ViT-Tiny PCA-Reduced Dataset (checkpoints/vit/pca/best_model.pth)
3. ViT-Tiny Random Undersampling (checkpoints/vit/undersampling/best_model.pth)
4. ViT-Tiny DDPM-Balanced Dataset (checkpoints/vit/gan_diffusion/best_model.pth)

Generates comparison tables (CSV), confusion matrices, and multi-panel performance figures.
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.metrics import compute_classification_metrics
from src.models.model_loader import load_trained_vit
from src.models.model_utils import RetinaDataset, get_vit_validation_transforms
from src.utils.constants import DR_CLASS_MAPPING, DR_CLASS_NAMES, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("CompareViT")


def evaluate_vit_model(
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


def run_vit_comparison():
    output_dir = PROJECT_ROOT / "outputs" / "vit" / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    val_csv = PROJECT_ROOT / "data" / "splits" / "validation.csv"
    val_img_dir = PROJECT_ROOT / "data" / "processed" / "validation"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_dataset = RetinaDataset(
        df_or_csv=val_csv,
        img_dir=val_img_dir,
        transform=get_vit_validation_transforms(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    models_to_evaluate = [
        ("ViT-Tiny Original", PROJECT_ROOT / "checkpoints" / "vit" / "original" / "best_model.pth"),
        ("ViT-Tiny PCA-Reduced", PROJECT_ROOT / "checkpoints" / "vit" / "pca" / "best_model.pth"),
        ("ViT-Tiny Random Undersampling", PROJECT_ROOT / "checkpoints" / "vit" / "undersampling" / "best_model.pth"),
        ("ViT-Tiny DDPM-Balanced", PROJECT_ROOT / "checkpoints" / "vit" / "gan_diffusion" / "best_model.pth"),
    ]

    results_table = []
    full_metrics_records = {}

    for name, ckpt_path in models_to_evaluate:
        if not ckpt_path.exists():
            logger.warning(f"Checkpoint not found for {name}: {ckpt_path}. Skipping.")
            continue

        logger.info(f"Evaluating {name} from {ckpt_path.name}...")
        model = load_trained_vit(ckpt_path, device=device)
        metrics, y_true, y_pred = evaluate_vit_model(model, val_loader, device=device)

        full_metrics_records[name] = metrics
        cm_metrics = metrics["classwise_metrics"]

        results_table.append({
            "Model": name,
            "Accuracy": metrics["accuracy"],
            "Macro Precision": metrics["macro_precision"],
            "Macro Recall": metrics["macro_recall"],
            "Macro F1": metrics["macro_f1"],
            "Weighted F1": metrics["weighted_f1"],
            "QWK": metrics["quadratic_weighted_kappa"],
            "Grade 0 Recall": cm_metrics["class_0_No DR"]["recall"],
            "Grade 1 Recall": cm_metrics["class_1_Mild"]["recall"],
            "Grade 2 Recall": cm_metrics["class_2_Moderate"]["recall"],
            "Grade 3 Recall": cm_metrics["class_3_Severe"]["recall"],
            "Grade 4 Recall": cm_metrics["class_4_Proliferative DR"]["recall"],
        })

        safe_name = name.lower().replace(" ", "_").replace("-", "_")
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
    comp_csv_path = output_dir / "vit_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    logger.info(f"Saved ViT comparison table to {comp_csv_path}")

    with open(output_dir / "detailed_vit_metrics.json", "w") as f:
        json.dump(full_metrics_records, f, indent=2)

    if not comp_df.empty:
        # 1. Overall ViT Comparison Chart
        fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
        x = np.arange(len(comp_df))
        w = 0.25

        ax.bar(x - w, comp_df["Accuracy"], w, label="Accuracy", color="#1f77b4")
        ax.bar(x, comp_df["Macro F1"], w, label="Macro F1", color="#2ca02c")
        ax.bar(x + w, comp_df["QWK"], w, label="QWK", color="#ff7f0e")

        ax.set_ylabel("Score", fontsize=11, fontweight="bold")
        ax.set_title("Overall ViT-Tiny Comparison Across Dataset Approaches", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["Model"], rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for i in range(len(comp_df)):
            ax.text(x[i] - w, comp_df["Accuracy"].iloc[i] + 0.02, f"{comp_df['Accuracy'].iloc[i]:.2f}", ha="center", fontsize=7)
            ax.text(x[i], comp_df["Macro F1"].iloc[i] + 0.02, f"{comp_df['Macro F1'].iloc[i]:.2f}", ha="center", fontsize=7)
            ax.text(x[i] + w, comp_df["QWK"].iloc[i] + 0.02, f"{comp_df['QWK'].iloc[i]:.2f}", ha="center", fontsize=7)

        plt.tight_layout()
        plt.savefig(output_dir / "overall_vit_comparison.png")
        plt.close()

        # 2. Grade-wise Recall Comparison Chart
        recall_cols = ["Grade 0 Recall", "Grade 1 Recall", "Grade 2 Recall", "Grade 3 Recall", "Grade 4 Recall"]
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        x = np.arange(len(comp_df))
        w = 0.15
        offsets = np.linspace(-w * 2, w * 2, len(recall_cols))
        colors = ["#3274a1", "#e1812c", "#3a923a", "#c03d3e", "#9672ac"]

        for idx, col in enumerate(recall_cols):
            ax.bar(x + offsets[idx], comp_df[col], w, label=col.replace(" Recall", ""), color=colors[idx])

        ax.set_ylabel("Recall Score", fontsize=11, fontweight="bold")
        ax.set_title("ViT-Tiny Grade-wise Recall Across Dataset Approaches", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["Model"], rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.legend(title="DR Grade", loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_dir / "vit_gradewise_recall.png")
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
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        x = np.arange(len(f1_df))
        grade_labels = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]
        for idx, g in enumerate(grade_labels):
            ax.bar(x + offsets[idx], f1_df[g], w, label=g, color=colors[idx])
        ax.set_ylabel("F1 Score", fontsize=11, fontweight="bold")
        ax.set_title("ViT-Tiny Grade-wise F1 Score Across Dataset Approaches", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(f1_df["Model"], rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.legend(title="DR Grade", loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_dir / "vit_gradewise_f1.png")
        plt.close()

    print("\n=== ViT-Tiny Model Comparison Table ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    run_vit_comparison()
