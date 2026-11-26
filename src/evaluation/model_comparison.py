"""Model and experiment comparison utilities for RetinaAI."""

from pathlib import Path
from typing import Dict, List, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("ModelComparison")


def compare_experiments(
    results: List[Dict[str, Union[str, float]]],
    output_csv_path: Union[str, Path],
    output_plot_path: Union[str, Path],
    title: str = "RetinaAI CNN Experiments Comparison",
) -> pd.DataFrame:
    """Generates comparison table and bar chart across completed experiments.
    
    Args:
        results: List of dicts, each containing: 'experiment_name', 'accuracy', 'macro_f1', 'qwk', 'val_loss'.
        output_csv_path: Path to save comparison CSV.
        output_plot_path: Path to save comparison PNG.
        title: Plot title.
        
    Returns:
        DataFrame of comparison metrics.
    """
    df = pd.DataFrame(results)
    csv_path = Path(output_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    logger.info(f"Comparison metrics table saved to {csv_path}")

    # Plot multi-bar chart
    plot_path = Path(output_plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    exp_names = df["experiment_name"].tolist()
    accuracies = df["accuracy"].tolist()
    macro_f1s = df["macro_f1"].tolist()
    qwks = df["quadratic_weighted_kappa"].tolist() if "quadratic_weighted_kappa" in df.columns else [0.0] * len(df)

    x = np.arange(len(exp_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    r1 = ax.bar(x - width, accuracies, width, label="Accuracy", color="#2b5c8f")
    r2 = ax.bar(x, macro_f1s, width, label="Macro F1", color="#3e8e7e")
    r3 = ax.bar(x + width, qwks, width, label="QWK", color="#d95f02")

    ax.set_ylabel("Metric Score", fontsize=10, fontweight="semibold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, fontsize=9, fontweight="semibold", rotation=15, ha="right")
    ax.set_ylim(0.0, 1.15)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    autolabel(r1)
    autolabel(r2)
    autolabel(r3)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    logger.info(f"Comparison plot saved to {plot_path}")

    return df
