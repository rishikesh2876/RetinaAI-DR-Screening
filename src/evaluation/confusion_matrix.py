"""Confusion matrix and classwise metric plotting utilities for RetinaAI."""

from pathlib import Path
from typing import Dict, List, Optional, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.utils.constants import DR_CLASS_NAMES, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("ConfusionMatrix")


def plot_confusion_matrix(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    output_path: Union[str, Path],
    class_names: Optional[List[str]] = None,
    normalize: bool = False,
    title: str = "RetinaAI CNN Confusion Matrix",
) -> None:
    """Plots and saves confusion matrix heatmap with counts and optional normalized values.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        output_path: Filepath where plot will be saved.
        class_names: Names for each class label.
        normalize: If True, displays percentages normalized over true labels.
        title: Title of the chart.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = class_names or DR_CLASS_NAMES

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    plt.figure(figsize=(8, 6.5), dpi=300)
    if normalize:
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)
        annot = np.empty_like(cm).astype(str)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=names,
            yticklabels=names,
            cbar=True,
            linewidths=0.5,
            linecolor="gray",
        )
    else:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=names,
            yticklabels=names,
            cbar=True,
            linewidths=0.5,
            linecolor="gray",
        )

    plt.title(title, fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Predicted DR Severity Grade", fontsize=10, fontweight="semibold")
    plt.ylabel("Ground Truth DR Severity Grade", fontsize=10, fontweight="semibold")
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    logger.info(f"Confusion matrix plot saved to {path}")


def plot_classwise_metrics(
    classwise_dict: Dict[str, Dict[str, Union[float, int, str]]],
    output_path: Union[str, Path],
    title: str = "Class-wise Precision, Recall, and F1-Score",
) -> None:
    """Plots grouped bar chart of class-wise Precision, Recall, and F1-score."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    labels = []
    precisions = []
    recalls = []
    f1s = []

    for key, data in classwise_dict.items():
        labels.append(data["class_name"])
        precisions.append(data["precision"])
        recalls.append(data["recall"])
        f1s.append(data["f1_score"])

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    rects1 = ax.bar(x - width, precisions, width, label="Precision", color="#2b5c8f")
    rects2 = ax.bar(x, recalls, width, label="Recall", color="#3e8e7e")
    rects3 = ax.bar(x + width, f1s, width, label="F1-Score", color="#d95f02")

    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=10, fontweight="semibold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, fontweight="semibold")
    ax.set_ylim(0.0, 1.15)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    logger.info(f"Class-wise metrics plot saved to {path}")
