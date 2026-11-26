"""
Final Internal Test Evaluation for RetinaAI
Selected Model: ViT-Tiny + Original Dataset
Checkpoint: checkpoints/vit/original/best_model.pth
Dataset: data/splits/test.csv (N=550)
Image directory: data/processed/test
"""

import json
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path("D:/Academics/DL/RetinaAI_DR_Screening").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_classification_metrics
from src.models.model_loader import load_trained_vit
from src.models.model_utils import RetinaDataset, get_vit_validation_transforms
from src.utils.constants import DR_CLASS_NAMES, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("FinalTestEvaluation")

PROJECT_ROOT = Path("D:/Academics/DL/RetinaAI_DR_Screening")
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/vit/original/best_model.pth"
TEST_CSV_PATH = PROJECT_ROOT / "data/splits/test.csv"
TEST_IMG_DIR = PROJECT_ROOT / "data/processed/test"
OUTPUT_DIR = PROJECT_ROOT / "outputs/final_evaluation"

DR_LABELS_FULL = [
    "Grade 0\n(No DR)",
    "Grade 1\n(Mild)",
    "Grade 2\n(Moderate)",
    "Grade 3\n(Severe)",
    "Grade 4\n(Proliferative)",
]
DR_CLASS_NAMES_PLAIN = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def run_test_evaluation():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verification of inputs
    logger.info("=== STEP 1: VERIFYING INPUTS ===")
    assert CHECKPOINT_PATH.exists(), f"Checkpoint missing: {CHECKPOINT_PATH}"
    assert TEST_CSV_PATH.exists(), f"Test CSV missing: {TEST_CSV_PATH}"
    assert TEST_IMG_DIR.exists(), f"Test image directory missing: {TEST_IMG_DIR}"

    test_df = pd.read_csv(TEST_CSV_PATH)
    logger.info(f"Loaded test CSV with {len(test_df)} entries.")
    assert len(test_df) == 550, f"Expected 550 test images, found {len(test_df)}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Evaluation running on device: {device}")

    # 2. Load model
    logger.info("=== STEP 2: LOADING SELECTED VIT-TINY MODEL ===")
    model = load_trained_vit(CHECKPOINT_PATH, device=device)
    model.eval()

    # 3. Setup Dataset and DataLoader
    transform = get_vit_validation_transforms()
    test_dataset = RetinaDataset(
        df_or_csv=test_df,
        img_dir=TEST_IMG_DIR,
        transform=transform,
    )
    logger.info(f"Initialized RetinaDataset with {len(test_dataset)} images.")

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    # 4. Inference
    logger.info("=== STEP 3: EXECUTING INFERENCE ON TEST SET ===")
    all_preds = []
    all_targets = []
    all_filenames = []

    with torch.no_grad():
        for images, targets, filenames in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=-1).cpu().numpy()
            
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())
            all_filenames.extend(filenames)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    assert len(y_true) == 550
    assert len(y_pred) == 550

    # 5. Compute Metrics
    logger.info("=== STEP 4: COMPUTING EVALUATION METRICS ===")
    metrics = compute_classification_metrics(y_true, y_pred)
    
    total_correct = int(np.sum(y_true == y_pred))
    total_incorrect = int(np.sum(y_true != y_pred))

    per_grade_stats = {}
    for g in range(NUM_CLASSES):
        c_name = DR_CLASS_NAMES_PLAIN[g]
        key = f"class_{g}_{c_name}"
        # support and correct/incorrect
        g_mask = (y_true == g)
        support = int(np.sum(g_mask))
        correct = int(np.sum(g_mask & (y_pred == g)))
        incorrect = int(np.sum(g_mask & (y_pred != g)))
        
        # classwise precision, recall, f1 from metrics dict
        p = metrics["classwise_metrics"][key]["precision"]
        r = metrics["classwise_metrics"][key]["recall"]
        f1 = metrics["classwise_metrics"][key]["f1_score"]
        
        per_grade_stats[f"Grade_{g}"] = {
            "grade": g,
            "class_name": c_name,
            "support": support,
            "correct_predictions": correct,
            "incorrect_predictions": incorrect,
            "precision": p,
            "recall": r,
            "f1_score": f1,
        }

    # Assembled full metrics dictionary
    final_metrics_payload = {
        "model_name": "ViT-Tiny + Original Dataset",
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "dataset_split": "Internal Test Split",
        "total_test_samples": len(y_true),
        "total_correct_predictions": total_correct,
        "total_incorrect_predictions": total_incorrect,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "quadratic_weighted_kappa": metrics["quadratic_weighted_kappa"],
        "grade_wise_statistics": per_grade_stats,
    }

    # Save final_test_metrics.json
    json_path = OUTPUT_DIR / "final_test_metrics.json"
    with open(json_path, "w") as f:
        json.dump(final_metrics_payload, f, indent=2)
    logger.info(f"Saved test metrics JSON to {json_path}")

    # 6. Save Predictions CSV
    predictions_df = pd.DataFrame({
        "Image filename": all_filenames,
        "Actual grade": y_true,
        "Predicted grade": y_pred,
        "Correct / Incorrect": ["Correct" if t == p else "Incorrect" for t, p in zip(y_true, y_pred)],
    })
    pred_csv_path = OUTPUT_DIR / "final_test_predictions.csv"
    predictions_df.to_csv(pred_csv_path, index=False)
    logger.info(f"Saved prediction CSV to {pred_csv_path}")

    # 7. Save Classification Report CSV
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=DR_CLASS_NAMES_PLAIN,
        output_dict=True,
        digits=4,
    )
    report_df = pd.DataFrame(report_dict).transpose().reset_index()
    report_df.rename(columns={"index": "Class"}, inplace=True)
    report_csv_path = OUTPUT_DIR / "final_test_classification_report.csv"
    report_df.to_csv(report_csv_path, index=False)
    logger.info(f"Saved classification report CSV to {report_csv_path}")

    # 8. Generate Visualizations (300 DPI)
    logger.info("=== STEP 5: GENERATING VISUALIZATIONS (300 DPI) ===")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]

    # 8.1 Raw Confusion Matrix
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=DR_CLASS_NAMES_PLAIN,
        yticklabels=DR_CLASS_NAMES_PLAIN,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor="#dddddd",
    )
    ax.set_title("Raw Confusion Matrix – ViT-Tiny Final Internal Test (N=550)", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Grade", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Grade", fontsize=10, fontweight="bold")
    plt.tight_layout()
    raw_cm_path = OUTPUT_DIR / "final_test_confusion_matrix.png"
    plt.savefig(raw_cm_path)
    plt.close()
    logger.info(f"Saved raw confusion matrix to {raw_cm_path}")

    # 8.2 Normalized Confusion Matrix
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=DR_CLASS_NAMES_PLAIN,
        yticklabels=DR_CLASS_NAMES_PLAIN,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor="#dddddd",
    )
    ax.set_title("Normalized Confusion Matrix – ViT-Tiny Final Internal Test (N=550)", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Grade", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Grade", fontsize=10, fontweight="bold")
    plt.tight_layout()
    norm_cm_path = OUTPUT_DIR / "final_test_normalized_confusion_matrix.png"
    plt.savefig(norm_cm_path)
    plt.close()
    logger.info(f"Saved normalized confusion matrix to {norm_cm_path}")

    # 8.3 Grade-wise Precision, Recall, and F1
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    x = np.arange(NUM_CLASSES)
    w = 0.24
    
    precisions = [per_grade_stats[f"Grade_{g}"]["precision"] for g in range(NUM_CLASSES)]
    recalls = [per_grade_stats[f"Grade_{g}"]["recall"] for g in range(NUM_CLASSES)]
    f1s = [per_grade_stats[f"Grade_{g}"]["f1_score"] for g in range(NUM_CLASSES)]

    bars_p = ax.bar(x - w, precisions, w, label="Precision", color="#1f77b4", edgecolor="black", linewidth=0.5)
    bars_r = ax.bar(x, recalls, w, label="Recall", color="#2ca02c", edgecolor="black", linewidth=0.5)
    bars_f = ax.bar(x + w, f1s, w, label="F1-Score", color="#ff7f0e", edgecolor="black", linewidth=0.5)

    for bars in [bars_p, bars_r, bars_f]:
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

    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("ViT-Tiny Final Internal Test: Grade-wise Performance (N=550)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(DR_LABELS_FULL, fontsize=9.5)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    classwise_path = OUTPUT_DIR / "final_test_classwise_metrics.png"
    plt.savefig(classwise_path)
    plt.close()
    logger.info(f"Saved classwise metrics chart to {classwise_path}")

    # 8.4 Overall Metrics Comparison Chart
    overall_labels = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted F1",
        "QWK",
    ]
    overall_values = [
        metrics["accuracy"],
        metrics["macro_precision"],
        metrics["macro_recall"],
        metrics["macro_f1"],
        metrics["weighted_f1"],
        metrics["quadratic_weighted_kappa"],
    ]

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=300)
    bars = ax.bar(overall_labels, overall_values, color=["#1f77b4", "#3274a1", "#2ca02c", "#e1812c", "#ff7f0e", "#9467bd"], edgecolor="black", linewidth=0.6, width=0.55)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("ViT-Tiny Overall Evaluation Metrics on Internal Test Dataset (N=550)", fontsize=11, fontweight="bold", pad=12)
    ax.set_ylim(0, 1.1)
    ax.set_xticks(range(len(overall_labels)))
    ax.set_xticklabels(overall_labels, rotation=15, ha="right", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    overall_path = OUTPUT_DIR / "final_test_overall_metrics.png"
    plt.savefig(overall_path)
    plt.close()
    logger.info(f"Saved overall metrics chart to {overall_path}")

    print("\n=== FINAL TEST EVALUATION COMPLETE ===")
    print(f"Total Images: {len(y_true)}")
    print(f"Total Correct: {total_correct} / {len(y_true)} ({metrics['accuracy']*100:.2f}%)")
    print(f"Total Incorrect: {total_incorrect} / {len(y_true)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"QWK: {metrics['quadratic_weighted_kappa']:.4f}")


if __name__ == "__main__":
    run_test_evaluation()
